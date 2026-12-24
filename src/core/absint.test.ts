import { describe, expect, it } from 'vitest';
import { Abs, TOP, constant, contains, excludes, fromValues, join, normalize, shiftAmounts, summarize, transfer } from './absint';
import { OPS } from './isa';
import { hash32 } from './u32';

const EDGE = [0, 1, 2, 3, 31, 32, 33, 0x7fffffff, 0x80000000, 0x80000001, 0xfffffffe, 0xffffffff, 0x55555555, 0xaaaaaaaa, 0xffff, 0xffff0000];

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = hash32(s + 0x9e3779b9));
}

function randomSet(r: () => number): number[] {
  const kind = r() % 5;
  const base = r();
  const n = 1 + (r() % 6);
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    switch (kind) {
      case 0: out.push(EDGE[r() % EDGE.length]); break;
      case 1: out.push((base ^ (r() & 0xff)) >>> 0); break;
      case 2: out.push(r() % 40); break;
      case 3: out.push((base & 0xffff0000) | (r() & 0x0f0f)); break;
      default: out.push(r()); break;
    }
  }
  return out;
}

function sampleFrom(a: Abs, r: () => number): number | null {
  for (let t = 0; t < 8; t++) {
    let v = ((r() & ~a.z & ~a.o) | a.o) >>> 0;
    if (t > 3 && a.hi - a.lo < 4096) v = a.lo + (r() % (a.hi - a.lo + 1));
    if (contains(a, v)) return v;
  }
  return null;
}

describe('abstract domain basics', () => {
  it('constants are exact', () => {
    for (const c of EDGE) {
      const a = constant(c);
      expect(contains(a, c)).toBe(true);
      expect(contains(a, (c + 1) >>> 0)).toBe(false);
    }
  });
  it('normalize keeps every member', () => {
    const r = rng(7);
    for (let i = 0; i < 2000; i++) {
      const vals = randomSet(r);
      const a = fromValues(vals);
      const n = normalize(a);
      for (const v of vals) expect(contains(n, v)).toBe(true);
    }
  });
  it('join is an upper bound', () => {
    const r = rng(11);
    for (let i = 0; i < 1000; i++) {
      const a = randomSet(r), b = randomSet(r);
      const j = join(fromValues(a), fromValues(b));
      for (const v of [...a, ...b]) expect(contains(j, v)).toBe(true);
    }
  });
  it('shift amount enumeration respects known bits and ranges', () => {
    expect(shiftAmounts(constant(5))).toEqual([5]);
    expect(shiftAmounts(constant(37))).toEqual([5]);
    expect(shiftAmounts(TOP).length).toBe(32);
    expect(shiftAmounts({ z: 0xfffffffe, o: 0, lo: 0, hi: 1 })).toEqual([0, 1]);
  });
});

describe('transfer functions are sound for every op', () => {
  for (const op of OPS) {
    it(op.id, () => {
      const r = rng(op.id.length * 7919 + op.id.charCodeAt(0));
      let checks = 0;
      for (let i = 0; i < 400; i++) {
        const as = randomSet(r), bs = randomSet(r);
        const A = fromValues(as), B = fromValues(bs);
        const out = transfer(op.id, A, B);
        for (const a of as) {
          for (const b of op.kind === 'unary' ? [0] : bs) {
            const v = op.fn(a, b) >>> 0;
            if (!contains(out, v)) throw new Error(`${op.id}(${a}, ${b}) = ${v} not in ${JSON.stringify(out)} from ${JSON.stringify(A)} ${JSON.stringify(B)}`);
            checks++;
          }
        }
        for (let k = 0; k < 4; k++) {
          const a = sampleFrom(A, r), b = op.kind === 'unary' ? 0 : sampleFrom(B, r);
          if (a === null || b === null) continue;
          const v = op.fn(a, b) >>> 0;
          if (!contains(out, v)) throw new Error(`${op.id}(${a}, ${b}) = ${v} not in ${JSON.stringify(out)} from ${JSON.stringify(A)} ${JSON.stringify(B)}`);
          checks++;
        }
      }
      expect(checks).toBeGreaterThan(400);
    });
  }
});

describe('transfer functions are precise on constants', () => {
  for (const op of OPS) {
    it(op.id, () => {
      for (const a of EDGE) for (const b of op.kind === 'unary' ? [0] : EDGE) {
        const out = transfer(op.id, constant(a), constant(b));
        expect(contains(out, op.fn(a, b))).toBe(true);
      }
    });
  }
  it('add, sub, xor, and, or, not, shifts are exact on constants', () => {
    for (const id of ['add', 'sub', 'xor', 'and', 'or', 'shl', 'shr', 'sar', 'rotl', 'rotr', 'mul']) {
      const op = OPS.find((o) => o.id === id)!;
      for (const a of EDGE) for (const b of EDGE) {
        const out = transfer(id, constant(a), constant(b));
        expect(out.lo).toBe(op.fn(a, b) >>> 0);
        expect(out.hi).toBe(op.fn(a, b) >>> 0);
      }
    }
  });
});

describe('family exclusion', () => {
  it('never excludes a family that contains a matching assignment', () => {
    const r = rng(99);
    const ids = ['and', 'or', 'xor', 'add', 'sub', 'shl', 'shr', 'sar', 'mul', 'umin', 'umax'];
    for (let i = 0; i < 3000; i++) {
      const id = ids[r() % ids.length];
      const op = OPS.find((o) => o.id === id)!;
      const n = 6;
      const u = Array.from({ length: n }, () => randomSet(r)[0]);
      const w = Array.from({ length: n }, () => randomSet(r)[0]);
      const g = u.map((x, s) => op.fn(x, w[s]) >>> 0);
      const res = transfer(id, fromValues(u), TOP);
      expect(excludes(res, summarize(g, null, n), true, true)).toBe(null);
    }
  });
  it('excludes impossible families', () => {
    const u = [0x0f, 0x0e, 0x0c];
    const g = [0x10, 0, 0];
    const res = transfer('and', fromValues(u), TOP);
    expect(excludes(res, summarize(g, null, 3), true, true)).toBe('bits');
    const res2 = transfer('shr', fromValues([10, 20, 30]), TOP);
    expect(excludes(res2, summarize([5, 40, 3], null, 3), false, true)).toBe('range');
  });
});
