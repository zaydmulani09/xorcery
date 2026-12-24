import * as U from './u32';

export interface Abs {
  z: number;
  o: number;
  lo: number;
  hi: number;
}

const FULL = 0xffffffff;

export const TOP: Abs = { z: 0, o: 0, lo: 0, hi: FULL };

export function constant(c: number): Abs {
  c >>>= 0;
  return { z: ~c >>> 0, o: c, lo: c, hi: c };
}

export function isBottom(a: Abs): boolean {
  return (a.z & a.o) !== 0 || a.lo > a.hi;
}

export function isConstant(a: Abs): boolean {
  return ((a.z | a.o) >>> 0) === FULL;
}

export function contains(a: Abs, v: number): boolean {
  v >>>= 0;
  return (v & a.z) === 0 && ((v & a.o) >>> 0) === a.o && v >= a.lo && v <= a.hi;
}

export function fromValues(vals: ArrayLike<number>, n = vals.length): Abs {
  let z = FULL, o = FULL, lo = FULL, hi = 0;
  for (let i = 0; i < n; i++) {
    const v = vals[i] >>> 0;
    z &= ~v;
    o &= v;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return { z: z >>> 0, o: o >>> 0, lo, hi };
}

export function join(a: Abs, b: Abs): Abs {
  return { z: (a.z & b.z) >>> 0, o: (a.o & b.o) >>> 0, lo: Math.min(a.lo, b.lo), hi: Math.max(a.hi, b.hi) };
}

function highMask(clzDiff: number): number {
  return clzDiff === 0 ? 0 : (FULL << (32 - clzDiff)) >>> 0;
}

export function normalize(a: Abs): Abs {
  let z = a.z >>> 0, o = a.o >>> 0, lo = a.lo >>> 0, hi = a.hi >>> 0;
  for (let i = 0; i < 2; i++) {
    lo = Math.max(lo, o);
    hi = Math.min(hi, ~z >>> 0);
    if (lo > hi || (z & o) !== 0) return { z, o, lo, hi };
    const mask = highMask(Math.clz32((lo ^ hi) >>> 0));
    o = (o | (lo & mask)) >>> 0;
    z = (z | (~lo & mask)) >>> 0;
  }
  return { z, o, lo, hi };
}

function bits(z: number, o: number): Abs {
  return normalize({ z: z >>> 0, o: o >>> 0, lo: 0, hi: FULL });
}

function range(lo: number, hi: number): Abs {
  return normalize({ z: 0, o: 0, lo, hi });
}

function meet(a: Abs, b: Abs): Abs {
  return normalize({ z: (a.z | b.z) >>> 0, o: (a.o | b.o) >>> 0, lo: Math.max(a.lo, b.lo), hi: Math.min(a.hi, b.hi) });
}

function lowMask(k: number): number {
  return k >= 32 ? FULL : ((1 << k) - 1) >>> 0;
}

function trailingOnes(m: number): number {
  m >>>= 0;
  return m === FULL ? 32 : U.ctz(~m >>> 0);
}

function addBits(az: number, ao: number, bz: number, bo: number, carry: number): { z: number; o: number } {
  const psz = ((~az >>> 0) + (~bz >>> 0) + carry) >>> 0;
  const pso = (ao + bo + carry) >>> 0;
  const ckz = ~(psz ^ az ^ bz) >>> 0;
  const cko = (pso ^ ao ^ bo) >>> 0;
  const known = ((az | ao) & (bz | bo) & (ckz | cko)) >>> 0;
  return { z: (~psz & known) >>> 0, o: (pso & known) >>> 0 };
}

function addAbs(a: Abs, b: Abs): Abs {
  const k = addBits(a.z, a.o, b.z, b.o, 0);
  const sumLo = a.lo + b.lo, sumHi = a.hi + b.hi;
  let r: Abs = { z: k.z, o: k.o, lo: 0, hi: FULL };
  if (sumHi <= FULL) r = { ...r, lo: sumLo, hi: sumHi };
  else if (sumLo > FULL) r = { ...r, lo: sumLo - 0x100000000, hi: sumHi - 0x100000000 };
  return normalize(r);
}

function subAbs(a: Abs, b: Abs): Abs {
  const k = addBits(a.z, a.o, b.o, b.z, 1);
  let r: Abs = { z: k.z, o: k.o, lo: 0, hi: FULL };
  if (a.lo >= b.hi) r = { ...r, lo: a.lo - b.hi, hi: a.hi - b.lo };
  else if (a.hi < b.lo) r = { ...r, lo: a.lo - b.hi + 0x100000000, hi: a.hi - b.lo + 0x100000000 };
  return normalize(r);
}

function mulAbs(a: Abs, b: Abs): Abs {
  if (isConstant(a) && isConstant(b)) return constant(U.mul(a.o, b.o));
  let z = 0, o = 0;
  const k = Math.min(trailingOnes(a.z | a.o), trailingOnes(b.z | b.o));
  if (k > 0) {
    const m = lowMask(k);
    const p = Math.imul(a.o, b.o) >>> 0;
    z |= ~p & m;
    o |= p & m;
  }
  const tz = Math.min(32, trailingOnes(a.z) + trailingOnes(b.z));
  if (tz > 0) z |= lowMask(tz);
  let lo = 0, hi = FULL;
  if (a.hi * b.hi <= FULL) { lo = a.lo * b.lo; hi = a.hi * b.hi; }
  return normalize({ z: z >>> 0, o: o >>> 0, lo, hi });
}

function shiftConst(id: string, a: Abs, s: number): Abs {
  switch (id) {
    case 'shl': {
      const z = ((a.z << s) | lowMask(s)) >>> 0, o = (a.o << s) >>> 0;
      if (a.hi * 2 ** s <= FULL) return normalize({ z, o, lo: a.lo * 2 ** s, hi: a.hi * 2 ** s });
      return bits(z, o);
    }
    case 'shr': {
      const z = ((a.z >>> s) | (~(FULL >>> s) >>> 0)) >>> 0, o = a.o >>> s;
      return normalize({ z, o, lo: a.lo >>> s, hi: a.hi >>> s });
    }
    case 'sar': {
      const z = (a.z >> s) >>> 0, o = (a.o >> s) >>> 0;
      if (a.z & 0x80000000) return normalize({ z, o, lo: a.lo >>> s, hi: a.hi >>> s });
      if (a.o & 0x80000000) return normalize({ z, o, lo: ((a.lo | 0) >> s) >>> 0, hi: ((a.hi | 0) >> s) >>> 0 });
      return bits(z, o);
    }
    case 'rotl': return bits(U.rotl(a.z, s), U.rotl(a.o, s));
    case 'rotr': return bits(U.rotr(a.z, s), U.rotr(a.o, s));
  }
  return TOP;
}

export function shiftAmounts(b: Abs): number[] {
  const zm = b.z & 31, om = b.o & 31;
  const out: number[] = [];
  for (let s = 0; s < 32; s++) {
    if ((s & zm) !== 0 || (s & om) !== om) continue;
    if (b.hi <= 31 && (s < b.lo || s > b.hi)) continue;
    out.push(s);
  }
  return out;
}

function shiftAbs(id: string, a: Abs, b: Abs): Abs {
  let r: Abs | null = null;
  for (const s of shiftAmounts(b)) {
    const x = shiftConst(id, a, s);
    r = r ? join(r, x) : x;
  }
  return r ?? TOP;
}

function signedRange(a: Abs): [number, number] {
  if (a.z & 0x80000000) return [a.lo, a.hi];
  if (a.o & 0x80000000) return [a.lo - 0x100000000, a.hi - 0x100000000];
  return [-0x80000000, 0x7fffffff];
}

const BOOL: Abs = { z: 0xfffffffe, o: 0, lo: 0, hi: 1 };

function decide(t: boolean, f: boolean): Abs {
  if (t) return constant(1);
  if (f) return constant(0);
  return BOOL;
}

function cmpAbs(id: string, a: Abs, b: Abs): Abs {
  switch (id) {
    case 'eq':
    case 'ne': {
      const differ = ((a.o & b.z) | (a.z & b.o)) !== 0 || a.hi < b.lo || b.hi < a.lo;
      const same = isConstant(a) && isConstant(b) && a.o === b.o;
      return id === 'eq' ? decide(same, differ) : decide(differ, same);
    }
    case 'ult': return decide(a.hi < b.lo, a.lo >= b.hi);
    case 'ule': return decide(a.hi <= b.lo, a.lo > b.hi);
    case 'slt': {
      const [al, ah] = signedRange(a), [bl, bh] = signedRange(b);
      return decide(ah < bl, al >= bh);
    }
    case 'sle': {
      const [al, ah] = signedRange(a), [bl, bh] = signedRange(b);
      return decide(ah <= bl, al > bh);
    }
  }
  return BOOL;
}

function countAbs(id: string, a: Abs): Abs {
  const maxV = ~a.z >>> 0, minV = a.o >>> 0;
  switch (id) {
    case 'clz': {
      const lo = Math.max(U.clz(maxV), U.clz(a.hi));
      const hi = Math.min(U.clz(minV), U.clz(a.lo));
      return range(lo, hi);
    }
    case 'ctz': {
      const lo = trailingOnes(a.z);
      const hi = minV === 0 ? 32 : U.ctz(minV);
      return range(Math.min(lo, hi), hi);
    }
    case 'popcnt': return range(U.popcnt(a.o), 32 - U.popcnt(a.z));
  }
  return TOP;
}

function divAbs(id: string, a: Abs, b: Abs): Abs {
  if (id === 'udiv') {
    if (b.hi === 0) return constant(FULL);
    const lo = Math.floor(a.lo / b.hi);
    if (b.lo > 0) return range(lo, Math.floor(a.hi / b.lo));
    return range(lo, FULL);
  }
  if (b.lo > 0) {
    if (a.hi < b.lo) return a;
    return range(0, Math.min(a.hi, b.hi - 1));
  }
  return range(0, a.hi);
}

function mulhiAbs(a: Abs, b: Abs): Abs {
  const lo = Number((BigInt(a.lo) * BigInt(b.lo)) >> 32n);
  const hi = Number((BigInt(a.hi) * BigInt(b.hi)) >> 32n);
  return range(lo, hi);
}

export function transfer(id: string, a: Abs, b: Abs = TOP): Abs {
  switch (id) {
    case 'add': return addAbs(a, b);
    case 'sub': return subAbs(a, b);
    case 'neg': return subAbs(constant(0), a);
    case 'and': return meet(bits(a.z | b.z, a.o & b.o), range(0, Math.min(a.hi, b.hi)));
    case 'or': return meet(bits(a.z & b.z, a.o | b.o), range(Math.max(a.lo, b.lo), FULL));
    case 'xor': return bits((a.z & b.z) | (a.o & b.o), (a.z & b.o) | (a.o & b.z));
    case 'not': return normalize({ z: a.o, o: a.z, lo: ~a.hi >>> 0, hi: ~a.lo >>> 0 });
    case 'mul': return mulAbs(a, b);
    case 'mulhi': return mulhiAbs(a, b);
    case 'shl': case 'shr': case 'sar': case 'rotl': case 'rotr': return shiftAbs(id, a, b);
    case 'clz': case 'ctz': case 'popcnt': return countAbs(id, a);
    case 'eq': case 'ne': case 'ult': case 'ule': case 'slt': case 'sle': return cmpAbs(id, a, b);
    case 'umin': return normalize({ z: a.z & b.z, o: a.o & b.o, lo: Math.min(a.lo, b.lo), hi: Math.min(a.hi, b.hi) });
    case 'umax': return normalize({ z: a.z & b.z, o: a.o & b.o, lo: Math.max(a.lo, b.lo), hi: Math.max(a.hi, b.hi) });
    case 'smin': case 'smax': return normalize({ z: a.z & b.z, o: a.o & b.o, lo: Math.min(a.lo, b.lo), hi: Math.max(a.hi, b.hi) });
    case 'bswap': return bits(U.bswap(a.z), U.bswap(a.o));
    case 'brev': return bits(U.brev(a.z), U.brev(a.o));
    case 'udiv': case 'urem': return divAbs(id, a, b);
  }
  return TOP;
}

export interface Summary {
  onesAny: number;
  zerosAny: number;
  min: number;
  max: number;
  exact: boolean;
}

export function summarize(v: ArrayLike<number>, m: ArrayLike<number> | null, n: number): Summary {
  let onesAny = 0, zerosAny = 0, min = FULL, max = 0, exact = true;
  for (let i = 0; i < n; i++) {
    const x = v[i] >>> 0;
    const mm = m ? m[i] >>> 0 : FULL;
    if (mm !== FULL) exact = false;
    onesAny |= x & mm;
    zerosAny |= ~x & mm;
    if (x < min) min = x;
    if (x > max) max = x;
  }
  return { onesAny: onesAny >>> 0, zerosAny: zerosAny >>> 0, min, max, exact };
}

export type PruneRule = 'bits' | 'range';

export function excludes(res: Abs, g: Summary, useBits: boolean, useRange: boolean): PruneRule | null {
  if (useBits && ((g.onesAny & res.z) !== 0 || (g.zerosAny & res.o) !== 0)) return 'bits';
  if (useRange && g.exact && (g.min < res.lo || g.max > res.hi)) return 'range';
  return null;
}
