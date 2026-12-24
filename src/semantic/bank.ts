import { Op } from '../core/isa';
import { fromValues } from '../core/absint';

export const KIND_INPUT = -1;
export const KIND_CONST = -2;
export const AUDIT = 8;

export interface BankOptions {
  maxEntries: number;
  maxCost: number;
  timeMs: number;
  immShifts: boolean;
}

export const DEFAULT_BANK: BankOptions = { maxEntries: 250_000, maxCost: 6, timeMs: 4000, immShifts: false };

export interface BankStats {
  entries: number;
  candidates: number;
  duplicates: number;
  costImproved: number;
  collisionsSplit: number;
  byCost: number[];
  buildMs: number;
  truncated: boolean;
  completeCost: number;
}

const SHIFT_IDS = new Set(['shl', 'shr', 'sar', 'rotl', 'rotr']);

function nextPow2(x: number): number {
  let p = 1;
  while (p < x) p <<= 1;
  return p;
}

export function hashVec(v: Uint32Array, off: number, n: number): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < n; i++) {
    h = Math.imul(h ^ v[off + i], 0x01000193);
    h ^= h >>> 13;
  }
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  return (h ^ (h >>> 13)) >>> 0;
}

function hashDiff(v: Uint32Array, off: number, n: number, mode: 0 | 1 | 2): number {
  const b = v[off];
  let h = 0x2545f491 + mode;
  for (let i = 1; i < n; i++) {
    const x = v[off + i];
    const d = mode === 0 ? (x ^ b) : mode === 1 ? (x - b) : (b - x);
    h = Math.imul(h ^ (d >>> 0), 0x01000193);
    h ^= h >>> 13;
  }
  return h >>> 0;
}

export class Bank {
  readonly n: number;
  readonly cap: number;
  readonly vecs: Uint32Array;
  readonly op: Int16Array;
  readonly a: Int32Array;
  readonly b: Int32Array;
  readonly cost: Uint8Array;
  readonly val: Uint32Array;
  readonly hashes: Uint32Array;
  readonly absZ: Uint32Array;
  readonly absO: Uint32Array;
  readonly absLo: Float64Array;
  readonly absHi: Float64Array;
  readonly dag: Int32Array[] = [];
  count = 0;
  private table: Int32Array;
  private tmask: number;
  private ptable: Int32Array;
  private pmask: number;
  private sigHead: Int32Array[] = [];
  private sigNext: Int32Array[] = [];
  private sigMask = 0;
  byCost: number[][] = [];
  leaves: number[] = [];
  inputs: number[] = [];
  poolConsts: number[] = [];
  imm: number[] = [];
  readonly stats: BankStats = { entries: 0, candidates: 0, duplicates: 0, costImproved: 0, collisionsSplit: 0, byCost: [], buildMs: 0, truncated: false, completeCost: 0 };
  private scratch: Uint32Array;

  constructor(readonly ops: Op[], readonly nInputs: number, readonly pool: number[], readonly samples: Uint32Array[], readonly opts: BankOptions) {
    this.n = samples[0].length;
    this.cap = opts.maxEntries + 64;
    this.vecs = new Uint32Array(this.cap * this.n);
    this.op = new Int16Array(this.cap);
    this.a = new Int32Array(this.cap);
    this.b = new Int32Array(this.cap);
    this.cost = new Uint8Array(this.cap);
    this.val = new Uint32Array(this.cap);
    this.hashes = new Uint32Array(this.cap);
    this.absZ = new Uint32Array(this.cap);
    this.absO = new Uint32Array(this.cap);
    this.absLo = new Float64Array(this.cap);
    this.absHi = new Float64Array(this.cap);
    const ts = nextPow2(this.cap * 2);
    this.table = new Int32Array(ts).fill(-1);
    this.tmask = ts - 1;
    this.ptable = new Int32Array(ts).fill(-1);
    this.pmask = ts - 1;
    this.scratch = new Uint32Array(this.n);
  }

  vecOff(e: number): number {
    return e * this.n;
  }

  isConst(e: number): boolean {
    return this.op[e] === KIND_CONST;
  }

  isInstr(e: number): boolean {
    return this.op[e] >= 0;
  }

  lookup(v: Uint32Array, off: number): number {
    const n = this.n;
    const h = hashVec(v, off, n);
    let i = h & this.tmask;
    for (;;) {
      const e = this.table[i];
      if (e < 0) return -1;
      if (this.hashes[e] === h && this.sameVec(e, v, off)) return e;
      i = (i + 1) & this.tmask;
    }
  }

  private sameVec(e: number, v: Uint32Array, off: number): boolean {
    const n = this.n, eo = e * n;
    for (let i = 0; i < n; i++) if (this.vecs[eo + i] !== v[off + i]) return false;
    return true;
  }

  private samePrimary(e: number, v: Uint32Array): boolean {
    const p = this.n - AUDIT, eo = e * this.n;
    for (let i = 0; i < p; i++) if (this.vecs[eo + i] !== v[i]) return false;
    return true;
  }

  private add(v: Uint32Array, opIdx: number, a: number, b: number, cost: number, val: number, dag: Int32Array, listed = true): number {
    const e = this.count++;
    this.vecs.set(v, e * this.n);
    this.op[e] = opIdx;
    this.a[e] = a;
    this.b[e] = b;
    this.cost[e] = cost;
    this.val[e] = val;
    const h = hashVec(v, 0, this.n);
    this.hashes[e] = h;
    let i = h & this.tmask;
    while (this.table[i] >= 0) i = (i + 1) & this.tmask;
    this.table[i] = e;
    const ph = hashVec(v, 0, this.n - AUDIT);
    let j = ph & this.pmask;
    for (;;) {
      const o = this.ptable[j];
      if (o < 0) { this.ptable[j] = e; break; }
      if (this.samePrimary(o, v)) { this.stats.collisionsSplit++; break; }
      j = (j + 1) & this.pmask;
    }
    const ab = fromValues(v);
    this.absZ[e] = ab.z; this.absO[e] = ab.o; this.absLo[e] = ab.lo; this.absHi[e] = ab.hi;
    this.dag[e] = dag;
    while (this.byCost.length <= cost) this.byCost.push([]);
    if (listed) this.byCost[cost].push(e);
    return e;
  }

  private leaf(v: Uint32Array, kind: number, val: number): number {
    const ex = this.lookup(v, 0);
    if (ex >= 0) return ex;
    return this.add(v, kind, -1, -1, 0, val, new Int32Array(0));
  }

  constEntry(c: number, listed = false): number {
    const v = this.scratch;
    v.fill(c >>> 0);
    const ex = this.lookup(v, 0);
    if (ex >= 0) return ex;
    if (this.count >= this.cap) return -1;
    return this.add(v.slice(), KIND_CONST, -1, -1, 0, c >>> 0, new Int32Array(0), listed);
  }

  private unionSize(da: Int32Array, db: Int32Array): number {
    let i = 0, j = 0, n = 0;
    while (i < da.length && j < db.length) {
      if (da[i] === db[j]) { i++; j++; } else if (da[i] < db[j]) i++; else j++;
      n++;
    }
    return n + (da.length - i) + (db.length - j);
  }

  private unionWith(da: Int32Array, db: Int32Array, self: number): Int32Array {
    const out = new Int32Array(da.length + db.length + 1);
    let i = 0, j = 0, k = 0;
    while (i < da.length && j < db.length) {
      if (da[i] === db[j]) { out[k++] = da[i]; i++; j++; }
      else if (da[i] < db[j]) out[k++] = da[i++];
      else out[k++] = db[j++];
    }
    while (i < da.length) out[k++] = da[i++];
    while (j < db.length) out[k++] = db[j++];
    let sorted = true;
    for (let t = 0; t < k; t++) if (out[t] === self) return out.slice(0, k);
    if (k > 0 && out[k - 1] > self) sorted = false;
    out[k++] = self;
    const r = out.slice(0, k);
    if (!sorted) r.sort();
    return r;
  }

  private evalInto(op: Op, a: number, b: number, out: Uint32Array): void {
    const n = this.n, V = this.vecs, ao = a * n, bo = b * n;
    switch (op.id) {
      case 'add': for (let i = 0; i < n; i++) out[i] = (V[ao + i] + V[bo + i]) >>> 0; return;
      case 'sub': for (let i = 0; i < n; i++) out[i] = (V[ao + i] - V[bo + i]) >>> 0; return;
      case 'and': for (let i = 0; i < n; i++) out[i] = (V[ao + i] & V[bo + i]) >>> 0; return;
      case 'or': for (let i = 0; i < n; i++) out[i] = (V[ao + i] | V[bo + i]) >>> 0; return;
      case 'xor': for (let i = 0; i < n; i++) out[i] = (V[ao + i] ^ V[bo + i]) >>> 0; return;
      case 'shl': for (let i = 0; i < n; i++) out[i] = (V[ao + i] << (V[bo + i] & 31)) >>> 0; return;
      case 'shr': for (let i = 0; i < n; i++) out[i] = V[ao + i] >>> (V[bo + i] & 31); return;
      case 'sar': for (let i = 0; i < n; i++) out[i] = (V[ao + i] >> (V[bo + i] & 31)) >>> 0; return;
      case 'not': for (let i = 0; i < n; i++) out[i] = ~V[ao + i] >>> 0; return;
      case 'neg': for (let i = 0; i < n; i++) out[i] = -V[ao + i] >>> 0; return;
      case 'mul': for (let i = 0; i < n; i++) out[i] = Math.imul(V[ao + i], V[bo + i]) >>> 0; return;
      default: {
        const f = op.fn;
        if (op.kind === 'unary') for (let i = 0; i < n; i++) out[i] = f(V[ao + i], 0) >>> 0;
        else for (let i = 0; i < n; i++) out[i] = f(V[ao + i], V[bo + i]) >>> 0;
      }
    }
  }

  private consider(opIdx: number, a: number, b: number): void {
    const op = this.ops[opIdx];
    const v = this.scratch;
    this.evalInto(op, a, b, v);
    this.stats.candidates++;
    const ex = this.lookup(v, 0);
    const da = this.dag[a], db = op.kind === 'unary' ? new Int32Array(0) : this.dag[b];
    if (ex >= 0) {
      this.stats.duplicates++;
      const lowest = Math.max(da.length, db.length) + 1;
      if (lowest < this.cost[ex] && this.isInstr(ex)) {
        const c = this.unionSize(da, db) + 1;
        if (c < this.cost[ex]) {
          this.op[ex] = opIdx; this.a[ex] = a; this.b[ex] = op.kind === 'unary' ? -1 : b;
          this.cost[ex] = c;
          this.dag[ex] = this.unionWith(da, db, ex);
          this.stats.costImproved++;
        }
      }
      return;
    }
    const e = this.count;
    const dag = this.unionWith(da, db, e);
    this.add(v.slice(), opIdx, a, op.kind === 'unary' ? -1 : b, dag.length, 0, dag);
  }

  build(): void {
    const t0 = performance.now();
    const deadline = t0 + this.opts.timeMs;
    const v = new Uint32Array(this.n);
    for (let i = 0; i < this.nInputs; i++) {
      for (let s = 0; s < this.n; s++) v[s] = this.samples[i][s];
      const e = this.leaf(v.slice(), KIND_INPUT, i);
      this.inputs.push(e);
      this.leaves.push(e);
    }
    for (const c of this.pool) {
      const e = this.constEntry(c, true);
      if (e >= 0 && !this.leaves.includes(e)) { this.poolConsts.push(e); this.leaves.push(e); }
    }
    if (this.opts.immShifts) for (let s = 0; s < 32; s++) this.imm.push(this.constEntry(s));
    const full = () => this.count >= this.opts.maxEntries;
    let stop = false;
    let completeCost = 0;
    const tick = (): boolean => {
      if (stop) return true;
      if (full() || ((this.stats.candidates & 1023) === 0 && performance.now() > deadline)) stop = true;
      return stop;
    };
    for (let s = 1; s <= this.opts.maxCost && !stop; s++) {
      const prev = this.byCost[s - 1] ?? [];
      for (let oi = 0; oi < this.ops.length && !stop; oi++) {
        const op = this.ops[oi];
        if (op.kind !== 'unary') continue;
        for (const e of prev) { if (this.isConst(e)) continue; this.consider(oi, e, -1); if (tick()) break; }
      }
      for (let cb = 0; cb <= (s - 1) >> 1 && !stop; cb++) {
        const ca = s - 1 - cb;
        const As = (this.byCost[ca] ?? []).slice();
        const Bs = (this.byCost[cb] ?? []).slice();
        const same = ca === cb;
        for (let oi = 0; oi < this.ops.length && !stop; oi++) {
          const op = this.ops[oi];
          if (op.kind === 'unary') continue;
          const shift = SHIFT_IDS.has(op.id);
          const amounts = cb === 0 && shift ? Array.from(new Set([...Bs, ...this.imm])) : Bs;
          const pair = (x: number, y: number): void => {
            if (x === y && !op.self) return;
            if (this.isConst(x) && this.isConst(y)) return;
            this.consider(oi, x, y);
          };
          for (const a of As) {
            if (stop) break;
            if (op.kind === 'comm') {
              for (const b of Bs) { if (same && b > a) continue; pair(a, b); if (tick()) break; }
              continue;
            }
            for (const b of amounts) { pair(a, b); if (tick()) break; }
            if (!same) for (const b of Bs) { pair(b, a); if (tick()) break; }
          }
        }
        if (cb === 0 && !stop) {
          for (let oi = 0; oi < this.ops.length && !stop; oi++) {
            const op = this.ops[oi];
            if (op.kind === 'unary') continue;
            for (const bb of prev) {
              if (stop) break;
              const d = this.dag[bb];
              for (let k = 0; k + 1 < d.length; k++) {
                const a = d[k];
                if (a === bb) continue;
                this.consider(oi, bb, a);
                if (op.kind === 'noncomm') this.consider(oi, a, bb);
                if (tick()) break;
              }
            }
          }
        }
      }
      if (!stop) completeCost = s;
    }
    this.stats.truncated = stop;
    this.stats.completeCost = completeCost;
    this.stats.entries = this.count;
    this.stats.byCost = this.byCost.map((l) => l.length);
    this.buildSignatures();
    this.stats.buildMs = performance.now() - t0;
  }

  private kbIdx: { kind: 'subset' | 'window'; samples: number[]; mask: number; head: Int32Array; next: Int32Array; hmask: number }[] = [];

  private keyOf(vec: Uint32Array, off: number, samples: number[], mask: number): number {
    let h = 0x9747b28c;
    for (const s of samples) {
      h = Math.imul(h ^ ((vec[off + s] & mask) >>> 0), 0x01000193);
      h ^= h >>> 15;
    }
    return h >>> 0;
  }

  private buildKbIndexes(): void {
    const specs: { kind: 'subset' | 'window'; samples: number[]; mask: number }[] = [];
    const P = this.n - AUDIT;
    for (let g = 0; g + 4 <= Math.min(P, 32); g += 4) specs.push({ kind: 'subset', samples: [g, g + 1, g + 2, g + 3], mask: 0xffffffff });
    for (const mask of [0x0000ffff, 0x00ffff00, 0xffff0000, 0x000000ff, 0xff000000]) specs.push({ kind: 'window', samples: [0, 1, 2, 3, 4], mask: mask >>> 0 });
    const size = nextPow2(Math.max(16, this.count * 2));
    for (const sp of specs) {
      const head = new Int32Array(size).fill(-1);
      const next = new Int32Array(this.count).fill(-1);
      for (let e = this.count - 1; e >= 0; e--) {
        if (this.isConst(e)) continue;
        const h = this.keyOf(this.vecs, e * this.n, sp.samples, sp.mask) & (size - 1);
        next[e] = head[h];
        head[h] = e;
      }
      this.kbIdx.push({ ...sp, head, next, hmask: size - 1 });
    }
  }

  kbCandidates(m: Uint32Array, v: Uint32Array): { list: Int32Array; head: number; next: Int32Array } | null {
    for (const ix of this.kbIdx) {
      let ok = true;
      for (const s of ix.samples) if (((m[s] & ix.mask) >>> 0) !== ix.mask) { ok = false; break; }
      if (!ok) continue;
      const h = this.keyOf(v, 0, ix.samples, ix.mask) & ix.hmask;
      return { list: ix.head, head: ix.head[h], next: ix.next };
    }
    return null;
  }

  private buildSignatures(): void {
    this.buildKbIndexes();
    const size = nextPow2(Math.max(16, this.count * 2));
    this.sigMask = size - 1;
    for (let m = 0; m < 2; m++) {
      const head = new Int32Array(size).fill(-1);
      const next = new Int32Array(this.count).fill(-1);
      for (let e = 0; e < this.count; e++) {
        if (this.isConst(e)) continue;
        const h = hashDiff(this.vecs, e * this.n, this.n, m as 0 | 1) & this.sigMask;
        next[e] = head[h];
        head[h] = e;
      }
      this.sigHead.push(head);
      this.sigNext.push(next);
    }
  }

  constMatches(mode: 'xor' | 'add' | 'rsub', g: Uint32Array, cb: (e: number, c: number) => boolean): void {
    const n = this.n;
    const table = mode === 'xor' ? 0 : 1;
    const hmode = mode === 'xor' ? 0 : mode === 'add' ? 1 : 2;
    const h = hashDiff(g, 0, n, hmode as 0 | 1 | 2) & this.sigMask;
    for (let e = this.sigHead[table][h]; e >= 0; e = this.sigNext[table][e]) {
      const eo = e * n;
      let c: number;
      if (mode === 'xor') c = (this.vecs[eo] ^ g[0]) >>> 0;
      else if (mode === 'add') c = (g[0] - this.vecs[eo]) >>> 0;
      else c = (g[0] + this.vecs[eo]) >>> 0;
      let ok = true;
      for (let i = 1; i < n && ok; i++) {
        const x = this.vecs[eo + i];
        const r = mode === 'xor' ? (x ^ c) >>> 0 : mode === 'add' ? (x + c) >>> 0 : (c - x) >>> 0;
        if (r !== g[i]) ok = false;
      }
      if (ok && cb(e, c)) return;
    }
  }
}
