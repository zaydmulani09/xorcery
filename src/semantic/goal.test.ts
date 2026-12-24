import { describe, expect, it } from 'vitest';
import { BackOp, MACROS, exactGoal, goalMatches, invert, invertMacro, macroForward, makeGoal } from './goal';
import * as U from '../core/u32';

const N = 24;
const EDGE = [0, 1, 2, 31, 32, 0x7fffffff, 0x80000000, 0xffffffff, 0xfffffffe, 0x55555555, 0x10, 0x100];

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = U.hash32(s + 0x9e3779b9));
}

function vec(r: () => number): Uint32Array {
  const v = new Uint32Array(N);
  for (let i = 0; i < N; i++) {
    const k = r() % 4;
    v[i] = k === 0 ? EDGE[r() % EDGE.length] : k === 1 ? r() % 40 : r();
  }
  return v;
}

const FWD: Record<BackOp, (u: number, w: number) => number> = {
  xor: (u, w) => U.xor(u, w), add: (u, w) => U.add(u, w), subL: (u, w) => U.sub(u, w), subR: (u, w) => U.sub(w, u),
  and: (u, w) => U.and(u, w), or: (u, w) => U.or(u, w), mul: (u, w) => U.mul(u, w),
  shl: (u, w) => U.shl(w, u), shr: (u, w) => U.shr(w, u), sar: (u, w) => U.sar(w, u), rotl: (u, w) => U.rotl(w, u), rotr: (u, w) => U.rotr(w, u),
  shlAmt: (u, w) => U.shl(u, w), shrAmt: (u, w) => U.shr(u, w), sarAmt: (u, w) => U.sar(u, w), rotlAmt: (u, w) => U.rotl(u, w), rotrAmt: (u, w) => U.rotr(u, w),
  umin: (u, w) => U.umin(u, w), umax: (u, w) => U.umax(u, w), smin: (u, w) => U.smin(u, w), smax: (u, w) => U.smax(u, w),
  not: (_u, w) => U.not(w), neg: (_u, w) => U.neg(w), bswap: (_u, w) => U.bswap(w), brev: (_u, w) => U.brev(w),
};

describe('backward transfer functions are sound', () => {
  for (const op of Object.keys(FWD) as BackOp[]) {
    it(op, () => {
      const r = rng(op.length * 131 + op.charCodeAt(0) * 7);
      for (let t = 0; t < 600; t++) {
        const u = vec(r), w = vec(r);
        const g = makeGoal(N);
        const partial = t % 2 === 1;
        for (let i = 0; i < N; i++) {
          const m = partial ? (r() | r()) >>> 0 : 0xffffffff;
          g.m[i] = m;
          g.v[i] = (FWD[op](u[i], w[i]) & m) >>> 0;
        }
        g.exact = !partial;
        const out = makeGoal(N);
        const ok = invert(op, g, u, 0, out);
        if (!ok) throw new Error(`${op} declared a satisfiable goal impossible`);
        if (!goalMatches(out, w, 0)) throw new Error(`${op}: true operand rejected by the derived goal`);
      }
    });
  }
  it('exact inverses are unique where the op is invertible', () => {
    const r = rng(5);
    for (const op of ['xor', 'add', 'subL', 'subR', 'not', 'neg', 'rotl', 'rotr', 'bswap', 'brev'] as BackOp[]) {
      const u = vec(r), w = vec(r);
      const g = exactGoal(Array.from(u, (x, i) => FWD[op](x, w[i])));
      const out = makeGoal(N);
      expect(invert(op, g, u, 0, out)).toBe(true);
      expect(out.exact).toBe(true);
      expect(Array.from(out.v)).toEqual(Array.from(w));
    }
  });
  it('rejects impossible and/or goals', () => {
    const u = new Uint32Array(N).fill(0x0f);
    const g = exactGoal(new Array(N).fill(0x10));
    expect(invert('and', g, u, 0, makeGoal(N))).toBe(false);
    expect(invert('or', exactGoal(new Array(N).fill(0x01)), u, 0, makeGoal(N))).toBe(false);
  });
});

describe('macro inverses', () => {
  for (const m of MACROS) {
    it(m.id, () => {
      const r = rng(m.id.charCodeAt(0) * 17 + m.id.length);
      for (let t = 0; t < 400; t++) {
        const k = new Uint32Array(N);
        for (let i = 0; i < N; i++) k[i] = t % 3 === 0 ? r() % 32 : (t % 31) + 1;
        const w = vec(r);
        const g = exactGoal(Array.from(w, (x, i) => macroForward(m.id, x, k[i])));
        const out = makeGoal(N);
        expect(invertMacro(m.id, g, k, 0, out)).toBe(true);
        expect(goalMatches(out, w, 0)).toBe(true);
      }
    });
  }
});
