import { Op } from '../core/isa';
import { freeKind, solveFreeConstant } from '../core/freeconst';
import { Abs, Summary, TOP, excludes, summarize, transfer } from '../core/absint';
import { hash32 } from '../core/u32';
import { Bank } from './bank';
import {
  BackOp, Goal, MACROS, MacroId, backOpsFor, forwardOpOf, goalHash, goalIsTrivial, goalMatches, invert, invertMacro,
  isShiftAmountPosition, knownOperandIsLeft, makeGoal,
} from './goal';
import { PNode } from './extract';

export interface BidirOptions {
  maxCost: number;
  timeMs: number;
  tiers: number[];
  macros: boolean;
  absBits: boolean;
  absRange: boolean;
  kbScanLimit: number;
  constMatch: boolean;
  constGoals: boolean;
  bound: boolean;
  backward: boolean;
}

export const DEFAULT_BIDIR: BidirOptions = {
  maxCost: 12, timeMs: 8000, tiers: [300, 30, 4], macros: true, absBits: true, absRange: true, kbScanLimit: 200, constMatch: true, constGoals: true, bound: true, backward: true,
};

export interface BidirStats {
  nodes: number;
  exactLookups: number;
  exactHits: number;
  constMatchHits: number;
  constGoalHits: number;
  kbScans: number;
  kbIndexed: number;
  kbHits: number;
  bounded: number;
  prunedBits: number;
  prunedRange: number;
  infeasible: number;
  memoHits: number;
  rootScanHits: number;
  rejectedLossy: number;
  costReached: number;
  timedOut: boolean;
  ms: number;
}

interface BackSpec { back: BackOp; opIdx: number; unary: boolean; left: boolean; amount: boolean; fop: string }
interface MacroSpec { id: MacroId; outer: number; inner: number; innerFirst: boolean }

export class BidirSearch {
  readonly stats: BidirStats = {
    nodes: 0, exactLookups: 0, exactHits: 0, constMatchHits: 0, constGoalHits: 0, kbScans: 0, kbIndexed: 0, kbHits: 0, bounded: 0, prunedBits: 0, prunedRange: 0,
    infeasible: 0, memoHits: 0, rootScanHits: 0, rejectedLossy: 0, costReached: 0, timedOut: false, ms: 0,
  };
  private readonly n: number;
  private readonly backs: BackSpec[] = [];
  private readonly macros: MacroSpec[] = [];
  private readonly tier: number[] = [];
  private readonly usedCount: Uint16Array;
  private used: number[] = [];
  private usedSig = 0;
  private memo = new Set<number>();
  private subs: Goal[] = [];
  private deadline = 0;
  private stopped = false;
  private scansLeft = 0;
  private ops: Op[];

  constructor(readonly bank: Bank, ops: Op[], readonly opts: BidirOptions) {
    this.ops = ops;
    this.n = bank.n;
    this.usedCount = new Uint16Array(bank.count + 1);
    const order = ['xor', 'add', 'sub', 'and', 'or', 'not', 'neg', 'shl', 'shr', 'sar', 'rotl', 'rotr', 'mul', 'umin', 'umax', 'smin', 'smax', 'bswap', 'brev'];
    for (const id of order) {
      const opIdx = ops.findIndex((o) => o.id === id);
      if (opIdx < 0) continue;
      for (const back of backOpsFor(id)) {
        this.backs.push({ back, opIdx, unary: ops[opIdx].kind === 'unary', left: knownOperandIsLeft(back), amount: isShiftAmountPosition(back), fop: forwardOpOf(back) });
      }
    }
    const shlIdx = ops.findIndex((o) => o.id === 'shl'), shrIdx = ops.findIndex((o) => o.id === 'shr');
    for (const m of MACROS) {
      const outer = ops.findIndex((o) => o.id === m.outer);
      const inner = m.inner === 'shl' ? shlIdx : shrIdx;
      if (outer >= 0 && inner >= 0) this.macros.push({ id: m.id, outer, inner, innerFirst: m.innerFirst });
    }
    for (let c = 1; c < bank.byCost.length; c++) for (const e of bank.byCost[c]) if (!bank.isConst(e)) this.tier.push(e);
    for (let d = 0; d < 64; d++) this.subs.push(makeGoal(this.n));
  }

  private abs(e: number): Abs {
    const b = this.bank;
    return { z: b.absZ[e], o: b.absO[e], lo: b.absLo[e], hi: b.absHi[e] };
  }

  private marginal(e: number): number {
    const d = this.bank.dag[e];
    let m = 0;
    for (let i = 0; i < d.length; i++) if (this.usedCount[d[i]] === 0) m++;
    return m;
  }

  private push(e: number): void {
    const d = this.bank.dag[e];
    for (let i = 0; i < d.length; i++) {
      if (this.usedCount[d[i]]++ === 0) { this.used.push(d[i]); this.usedSig ^= hash32(d[i] + 1); }
    }
  }

  private pop(e: number): void {
    const d = this.bank.dag[e];
    for (let i = 0; i < d.length; i++) {
      if (--this.usedCount[d[i]] === 0) {
        this.usedSig ^= hash32(d[i] + 1);
        const k = this.used.lastIndexOf(d[i]);
        if (k >= 0) this.used.splice(k, 1);
      }
    }
  }

  evalNode(node: PNode): Uint32Array {
    const n = this.n;
    if (node.t === 'e') return this.bank.vecs.slice(node.id * n, node.id * n + n);
    if (node.t === 'c') return new Uint32Array(n).fill(node.c >>> 0);
    const op = this.ops[node.op];
    const a = this.evalNode(node.a);
    const b = node.b ? this.evalNode(node.b) : null;
    const out = new Uint32Array(n);
    for (let i = 0; i < n; i++) out[i] = op.fn(a[i], b ? b[i] : 0) >>> 0;
    return out;
  }

  private accept(node: PNode, g: Goal): boolean {
    const ok = goalMatches(g, this.evalNode(node), 0);
    if (!ok) this.stats.rejectedLossy++;
    return ok;
  }

  private nodeOf(e: number): PNode {
    return this.bank.isConst(e) ? { t: 'c', c: this.bank.val[e] } : { t: 'e', id: e };
  }

  private constGoal(g: Goal): number | null {
    let one = 0, zero = 0;
    for (let i = 0; i < this.n; i++) {
      one |= g.v[i];
      zero |= g.m[i] & ~g.v[i];
    }
    if ((one & zero) !== 0) return null;
    return one >>> 0;
  }

  private exhaustive = false;

  private match(g: Goal, R: number): PNode | null {
    const bank = this.bank;
    this.exhaustive = true;
    if (g.exact) {
      this.stats.exactLookups++;
      const e = bank.lookup(g.v, 0);
      if (e >= 0) {
        if (this.marginal(e) <= R) { this.stats.exactHits++; return this.nodeOf(e); }
        this.exhaustive = false;
      }
      if (this.opts.constGoals) {
        const c = g.v[0];
        let same = true;
        for (let i = 1; i < this.n; i++) if (g.v[i] !== c) { same = false; break; }
        if (same) { this.stats.constGoalHits++; return { t: 'c', c }; }
      }
      return null;
    }
    if (goalIsTrivial(g)) return { t: 'c', c: 0 };
    for (const e of bank.leaves) if (goalMatches(g, bank.vecs, e * this.n)) return this.nodeOf(e);
    for (const e of this.used) if (goalMatches(g, bank.vecs, e * this.n)) return this.nodeOf(e);
    if (this.opts.constGoals) {
      const c = this.constGoal(g);
      if (c !== null) { this.stats.constGoalHits++; return { t: 'c', c }; }
    }
    if (R < 1) return null;
    const V = bank.vecs, n = this.n;
    const idx = bank.kbCandidates(g.m, g.v);
    if (idx) {
      this.stats.kbIndexed++;
      for (let e = idx.head; e >= 0; e = idx.next[e]) {
        if (!goalMatches(g, V, e * n)) continue;
        if (this.marginal(e) > R) { this.exhaustive = false; continue; }
        this.stats.kbHits++;
        return { t: 'e', id: e };
      }
      return null;
    }
    if (this.scansLeft <= 0) { this.exhaustive = false; return null; }
    this.scansLeft--;
    this.stats.kbScans++;
    const m0 = g.m[0], v0 = g.v[0];
    for (let c = 1; c < bank.byCost.length; c++) {
      if (c > R + this.used.length) { this.exhaustive = false; break; }
      for (const e of bank.byCost[c]) {
        if (((V[e * n] & m0) >>> 0) !== v0) continue;
        if (!goalMatches(g, V, e * n)) continue;
        if (this.marginal(e) > R) { this.exhaustive = false; continue; }
        this.stats.kbHits++;
        return { t: 'e', id: e };
      }
    }
    return null;
  }

  private constMatch(g: Goal, R: number): PNode | null {
    if (!this.opts.constMatch || !g.exact || R < 1) return null;
    let found: PNode | null = null;
    const tryMode = (mode: 'xor' | 'add' | 'rsub', id: string) => {
      const oi = this.ops.findIndex((o) => o.id === id);
      if (oi < 0 || found) return;
      this.bank.constMatches(mode, g.v, (e, c) => {
        if (this.marginal(e) > R - 1) return false;
        const en = this.nodeOf(e), cn: PNode = { t: 'c', c };
        found = mode === 'rsub' ? { t: 'op', op: oi, a: cn, b: en } : { t: 'op', op: oi, a: en, b: cn };
        return true;
      });
    };
    tryMode('xor', 'xor');
    tryMode('add', 'add');
    tryMode('rsub', 'sub');
    if (found) this.stats.constMatchHits++;
    return found;
  }

  private sources(d: number, R: number, amount: boolean, fn: (e: number, mu: number) => boolean): boolean {
    const bank = this.bank;
    for (const e of bank.leaves) if (fn(e, 0)) return true;
    if (amount) for (const e of bank.imm) if (fn(e, 0)) return true;
    for (let i = 0; i < this.used.length; i++) if (fn(this.used[i], 0)) return true;
    const T = this.opts.tiers[d] ?? 0;
    if (R >= 1) {
      for (let i = 0; i < T && i < this.tier.length; i++) {
        const e = this.tier[i];
        if (bank.cost[e] > R + this.used.length) break;
        if (this.usedCount[e] > 0) continue;
        const mu = this.marginal(e);
        if (mu > R) continue;
        if (fn(e, mu)) return true;
      }
    }
    return false;
  }

  private tick(): boolean {
    if (this.stopped) return true;
    if ((++this.stats.nodes & 1023) === 0 && performance.now() > this.deadline) { this.stopped = true; this.stats.timedOut = true; }
    return this.stopped;
  }

  private solve(g: Goal, R: number, d: number): PNode | null {
    if (this.tick()) return null;
    const hit = this.match(g, R);
    if (hit) return hit;
    if (R <= 0) return null;
    const exhaustive = this.exhaustive;
    const cm = this.constMatch(g, R);
    if (cm) return cm;
    if (!this.opts.backward) return null;
    if (this.opts.bound && exhaustive && R < this.bank.stats.completeCost + 1 - this.used.length) { this.stats.bounded++; return null; }
    const key = (goalHash(g) ^ Math.imul(R + 1, 0x9e3779b1) ^ this.usedSig) >>> 0;
    if (this.memo.has(key)) { this.stats.memoHits++; return null; }
    const sub = this.subs[d];
    const gs: Summary = summarize(g.v, g.exact ? null : g.m, this.n);
    const bank = this.bank;

    for (const bs of this.backs) {
      if (!bs.unary) continue;
      if (!invert(bs.back, g, null, 0, sub)) { this.stats.infeasible++; continue; }
      const r = this.solve(sub, R - 1, d + 1);
      if (r) {
        const node: PNode = { t: 'op', op: bs.opIdx, a: r, b: null };
        if (this.accept(node, g)) return node;
      }
      if (this.stopped) return null;
    }

    for (const bs of this.backs) {
      if (bs.unary) continue;
      let res: PNode | null = null;
      this.sources(d, R - 1, bs.amount, (u, mu) => {
        if (mu > R - 1) return false;
        if (this.opts.absBits || this.opts.absRange) {
          const ua = this.abs(u);
          const out = bs.amount ? transfer(bs.fop, TOP, ua) : transfer(bs.fop, ua, TOP);
          const rule = excludes(out, gs, this.opts.absBits, this.opts.absRange);
          if (rule) { if (rule === 'bits') this.stats.prunedBits++; else this.stats.prunedRange++; return false; }
        }
        if (!invert(bs.back, g, bank.vecs, u * this.n, sub)) { this.stats.infeasible++; return false; }
        if (goalIsTrivial(sub)) return false;
        this.push(u);
        const r = this.solve(sub, R - 1 - mu, d + 1);
        this.pop(u);
        if (!r) return this.stopped;
        const un = this.nodeOf(u);
        const node: PNode = bs.left ? { t: 'op', op: bs.opIdx, a: un, b: r } : { t: 'op', op: bs.opIdx, a: r, b: un };
        if (!this.accept(node, g)) return this.stopped;
        res = node;
        return true;
      });
      if (res) return res;
      if (this.stopped) return null;
    }

    if (this.opts.macros && g.exact && R >= 2) {
      for (const m of this.macros) {
        let res: PNode | null = null;
        this.sources(d, R - 2, true, (u, mu) => {
          if (mu > R - 2) return false;
          if (!invertMacro(m.id, g, bank.vecs, u * this.n, sub)) { this.stats.infeasible++; return false; }
          this.push(u);
          const r = this.solve(sub, R - 2 - mu, d + 1);
          this.pop(u);
          if (!r) return this.stopped;
          const un = this.nodeOf(u);
          const inner: PNode = { t: 'op', op: m.inner, a: r, b: un };
          const node: PNode = m.innerFirst ? { t: 'op', op: m.outer, a: inner, b: r } : { t: 'op', op: m.outer, a: r, b: inner };
          if (!this.accept(node, g)) return this.stopped;
          res = node;
          return true;
        });
        if (res) return res;
        if (this.stopped) return null;
      }
    }

    this.memo.add(key);
    return null;
  }

  private rootScan(target: Uint32Array, C: number): PNode | null {
    const bank = this.bank;
    const list = C === 1 ? bank.leaves : bank.byCost[C - 1] ?? [];
    const n = this.n;
    for (let oi = 0; oi < this.ops.length; oi++) {
      const op = this.ops[oi];
      if (!freeKind(op)) continue;
      for (const e of list) {
        if (bank.isConst(e)) continue;
        const sol = solveFreeConstant(op, bank.vecs.subarray(e * n, e * n + n), target);
        if (!sol) continue;
        this.stats.rootScanHits++;
        const en = this.nodeOf(e), cn: PNode = { t: 'c', c: sol.c };
        return sol.pos === 'b' ? { t: 'op', op: oi, a: en, b: cn } : { t: 'op', op: oi, a: cn, b: en };
      }
    }
    return null;
  }

  run(target: Goal, minCost = 1): { node: PNode; cost: number } | null {
    const t0 = performance.now();
    this.deadline = t0 + this.opts.timeMs;
    this.stopped = false;
    try {
      for (let C = Math.max(1, minCost); C <= this.opts.maxCost; C++) {
        this.stats.costReached = C;
        this.memo.clear();
        this.scansLeft = this.opts.kbScanLimit;
        const rs = this.rootScan(target.v, C);
        if (rs) return { node: rs, cost: C };
        const r = this.solve(target, C, 0);
        if (r) return { node: r, cost: C };
        if (this.stopped) return null;
      }
      return null;
    } finally {
      this.stats.ms = performance.now() - t0;
    }
  }
}
