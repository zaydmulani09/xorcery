import { inv32 } from '../core/freeconst';
import * as U from '../core/u32';

const FULL = 0xffffffff;

export interface Goal {
  m: Uint32Array;
  v: Uint32Array;
  exact: boolean;
}

export function makeGoal(n: number): Goal {
  return { m: new Uint32Array(n), v: new Uint32Array(n), exact: false };
}

export function exactGoal(v: ArrayLike<number>): Goal {
  const n = v.length;
  const g = makeGoal(n);
  for (let i = 0; i < n; i++) { g.m[i] = FULL; g.v[i] = v[i] >>> 0; }
  g.exact = true;
  return g;
}

export function finishGoal(g: Goal): void {
  let ex = true;
  for (let i = 0; i < g.m.length; i++) if (g.m[i] !== FULL) { ex = false; break; }
  g.exact = ex;
}

export function goalHash(g: Goal): number {
  let h = g.exact ? 0x811c9dc5 : 0x2545f491;
  for (let i = 0; i < g.v.length; i++) {
    h = Math.imul(h ^ g.v[i], 0x01000193);
    if (!g.exact) h = Math.imul(h ^ g.m[i], 0x85ebca6b);
    h ^= h >>> 13;
  }
  return h >>> 0;
}

export function goalMatches(g: Goal, vec: Uint32Array, off: number): boolean {
  const n = g.v.length;
  if (g.exact) {
    for (let i = 0; i < n; i++) if (vec[off + i] !== g.v[i]) return false;
    return true;
  }
  for (let i = 0; i < n; i++) if (((vec[off + i] & g.m[i]) >>> 0) !== g.v[i]) return false;
  return true;
}

export function goalIsTrivial(g: Goal): boolean {
  for (let i = 0; i < g.m.length; i++) if (g.m[i] !== 0) return false;
  return true;
}

function low(k: number): number {
  return k >= 32 ? FULL : k <= 0 ? 0 : ((1 << k) - 1) >>> 0;
}

function trailingOnes(m: number): number {
  m >>>= 0;
  return m === FULL ? 32 : U.ctz(~m >>> 0);
}

export type BackOp =
  | 'xor' | 'add' | 'subL' | 'subR' | 'and' | 'or' | 'mul'
  | 'shl' | 'shr' | 'sar' | 'rotl' | 'rotr'
  | 'shlAmt' | 'shrAmt' | 'sarAmt' | 'rotlAmt' | 'rotrAmt'
  | 'umin' | 'umax' | 'smin' | 'smax'
  | 'not' | 'neg' | 'bswap' | 'brev';

export const UNARY_BACK: BackOp[] = ['not', 'neg', 'bswap', 'brev'];

export function backOpsFor(opId: string): BackOp[] {
  switch (opId) {
    case 'xor': return ['xor'];
    case 'add': return ['add'];
    case 'sub': return ['subL', 'subR'];
    case 'and': return ['and'];
    case 'or': return ['or'];
    case 'mul': return ['mul'];
    case 'shl': return ['shl', 'shlAmt'];
    case 'shr': return ['shr', 'shrAmt'];
    case 'sar': return ['sar', 'sarAmt'];
    case 'rotl': return ['rotl', 'rotlAmt'];
    case 'rotr': return ['rotr', 'rotrAmt'];
    case 'umin': case 'umax': case 'smin': case 'smax': return [opId];
    case 'not': case 'neg': case 'bswap': case 'brev': return [opId];
  }
  return [];
}

export function forwardOpOf(b: BackOp): string {
  switch (b) {
    case 'subL': case 'subR': return 'sub';
    case 'shlAmt': return 'shl';
    case 'shrAmt': return 'shr';
    case 'sarAmt': return 'sar';
    case 'rotlAmt': return 'rotl';
    case 'rotrAmt': return 'rotr';
  }
  return b;
}

export function knownOperandIsLeft(b: BackOp): boolean {
  return b === 'subL' || b === 'shlAmt' || b === 'shrAmt' || b === 'sarAmt' || b === 'rotlAmt' || b === 'rotrAmt';
}

export function isShiftAmountPosition(b: BackOp): boolean {
  return b === 'shl' || b === 'shr' || b === 'sar' || b === 'rotl' || b === 'rotr';
}

function lowKnown(g: number, m: number, w: number, out: Goal, i: number): void {
  const k = trailingOnes(m);
  const lm = low(k);
  out.m[i] = lm;
  out.v[i] = (w & lm) >>> 0;
}

function amountMask(op: string, u: number, g: number, m: number, out: Goal, i: number): boolean {
  let agree1 = 31, agree0 = 31, any = false;
  for (let s = 0; s < 32; s++) {
    let r: number;
    switch (op) {
      case 'shl': r = (u << s) >>> 0; break;
      case 'shr': r = u >>> s; break;
      case 'sar': r = (u >> s) >>> 0; break;
      case 'rotl': r = U.rotl(u, s); break;
      default: r = U.rotr(u, s); break;
    }
    if (((r ^ g) & m) !== 0) continue;
    any = true;
    agree1 &= s;
    agree0 &= ~s;
  }
  if (!any) return false;
  out.m[i] = (agree1 | agree0) & 31;
  out.v[i] = agree1 & 31;
  return true;
}

export function invert(op: BackOp, g: Goal, u: Uint32Array | null, uOff: number, out: Goal): boolean {
  const n = g.v.length;
  for (let i = 0; i < n; i++) {
    const gv = g.v[i], m = g.m[i];
    const uv = u ? u[uOff + i] : 0;
    switch (op) {
      case 'xor': out.m[i] = m; out.v[i] = ((gv ^ uv) & m) >>> 0; break;
      case 'not': out.m[i] = m; out.v[i] = (~gv & m) >>> 0; break;
      case 'add': if (m === FULL) { out.m[i] = FULL; out.v[i] = (gv - uv) >>> 0; } else lowKnown(gv, m, gv - uv, out, i); break;
      case 'subL': if (m === FULL) { out.m[i] = FULL; out.v[i] = (uv - gv) >>> 0; } else lowKnown(gv, m, uv - gv, out, i); break;
      case 'subR': if (m === FULL) { out.m[i] = FULL; out.v[i] = (gv + uv) >>> 0; } else lowKnown(gv, m, gv + uv, out, i); break;
      case 'neg': if (m === FULL) { out.m[i] = FULL; out.v[i] = -gv >>> 0; } else lowKnown(gv, m, -gv, out, i); break;
      case 'and':
        if ((gv & m & ~uv) !== 0) return false;
        out.m[i] = (m & uv) >>> 0; out.v[i] = (gv & m & uv) >>> 0;
        break;
      case 'or':
        if ((~gv & m & uv) !== 0) return false;
        out.m[i] = (m & ~uv) >>> 0; out.v[i] = (gv & m & ~uv) >>> 0;
        break;
      case 'mul': {
        if (uv === 0) {
          if ((gv & m) !== 0) return false;
          out.m[i] = 0; out.v[i] = 0;
          break;
        }
        const k = U.ctz(uv);
        if ((gv & m & low(k)) !== 0) return false;
        const j = Math.min(32 - k, trailingOnes(m >>> k));
        const lm = low(j);
        out.m[i] = lm;
        out.v[i] = (Math.imul(gv >>> k, inv32(uv >>> k)) & lm) >>> 0;
        break;
      }
      case 'shl': {
        const s = uv & 31;
        if ((gv & m & low(s)) !== 0) return false;
        out.m[i] = m >>> s; out.v[i] = (gv >>> s) & (m >>> s);
        break;
      }
      case 'shr': {
        const s = uv & 31;
        if ((gv & m & ~(FULL >>> s)) !== 0) return false;
        out.m[i] = (m << s) >>> 0; out.v[i] = ((gv << s) & (m << s)) >>> 0;
        break;
      }
      case 'sar': {
        const s = uv & 31;
        let om = (m << s) >>> 0, ov = ((gv << s) & om) >>> 0;
        if (s > 0) {
          const hi = (FULL << (32 - s)) >>> 0;
          const km = (m & hi) >>> 0;
          if (km !== 0) {
            const ones = (gv & km) >>> 0;
            if (ones !== 0 && ones !== km) return false;
            const b = ones !== 0 ? 0x80000000 : 0;
            if ((om & 0x80000000) !== 0 && ((ov & 0x80000000) >>> 0) !== b) return false;
            om = (om | 0x80000000) >>> 0;
            ov = ((ov & 0x7fffffff) | b) >>> 0;
          }
        }
        out.m[i] = om; out.v[i] = ov;
        break;
      }
      case 'rotl': { const s = uv & 31; out.m[i] = U.rotr(m, s); out.v[i] = U.rotr(gv, s) & U.rotr(m, s); break; }
      case 'rotr': { const s = uv & 31; out.m[i] = U.rotl(m, s); out.v[i] = U.rotl(gv, s) & U.rotl(m, s); break; }
      case 'bswap': out.m[i] = U.bswap(m); out.v[i] = U.bswap(gv) & U.bswap(m); break;
      case 'brev': out.m[i] = U.brev(m); out.v[i] = U.brev(gv) & U.brev(m); break;
      case 'shlAmt': if (!amountMask('shl', uv, gv, m, out, i)) return false; break;
      case 'shrAmt': if (!amountMask('shr', uv, gv, m, out, i)) return false; break;
      case 'sarAmt': if (!amountMask('sar', uv, gv, m, out, i)) return false; break;
      case 'rotlAmt': if (!amountMask('rotl', uv, gv, m, out, i)) return false; break;
      case 'rotrAmt': if (!amountMask('rotr', uv, gv, m, out, i)) return false; break;
      case 'umin': case 'umax': case 'smin': case 'smax': {
        const differs = ((gv ^ uv) & m) !== 0;
        if (m === FULL) {
          const signed = op === 'smin' || op === 'smax';
          const a = signed ? gv | 0 : gv, b = signed ? uv | 0 : uv;
          const isMin = op === 'umin' || op === 'smin';
          if (a === b) { out.m[i] = 0; out.v[i] = 0; break; }
          if (isMin ? a > b : a < b) return false;
          out.m[i] = FULL; out.v[i] = gv;
          break;
        }
        if (differs) { out.m[i] = m; out.v[i] = (gv & m) >>> 0; } else { out.m[i] = 0; out.v[i] = 0; }
        break;
      }
      default: return false;
    }
  }
  finishGoal(out);
  return true;
}

export type MacroId = 'xorshr' | 'xorshl' | 'addshl' | 'subshl' | 'shlsub';

export const MACROS: { id: MacroId; outer: string; inner: string; innerFirst: boolean }[] = [
  { id: 'xorshr', outer: 'xor', inner: 'shr', innerFirst: false },
  { id: 'xorshl', outer: 'xor', inner: 'shl', innerFirst: false },
  { id: 'addshl', outer: 'add', inner: 'shl', innerFirst: false },
  { id: 'subshl', outer: 'sub', inner: 'shl', innerFirst: false },
  { id: 'shlsub', outer: 'sub', inner: 'shl', innerFirst: true },
];

export function macroForward(id: MacroId, w: number, k: number): number {
  const s = k & 31;
  switch (id) {
    case 'xorshr': return (w ^ (w >>> s)) >>> 0;
    case 'xorshl': return (w ^ (w << s)) >>> 0;
    case 'addshl': return (w + (w << s)) >>> 0;
    case 'subshl': return (w - (w << s)) >>> 0;
    case 'shlsub': return ((w << s) - w) >>> 0;
  }
}

export function invertMacro(id: MacroId, g: Goal, u: Uint32Array, uOff: number, out: Goal): boolean {
  if (!g.exact) return false;
  const n = g.v.length;
  for (let i = 0; i < n; i++) {
    const gv = g.v[i];
    const s = u[uOff + i] & 31;
    if (s === 0) {
      if (id === 'addshl') {
        if (gv & 1) return false;
        out.m[i] = 0x7fffffff; out.v[i] = gv >>> 1;
      } else {
        if (gv !== 0) return false;
        out.m[i] = 0; out.v[i] = 0;
      }
      continue;
    }
    let w: number;
    switch (id) {
      case 'xorshr': { w = gv; for (let t = s; t < 32; t += s) w ^= gv >>> t; break; }
      case 'xorshl': { w = gv; for (let t = s; t < 32; t += s) w ^= gv << t; break; }
      case 'addshl': w = Math.imul(gv, inv32((1 + 2 ** s) >>> 0)); break;
      case 'subshl': w = Math.imul(gv, inv32((1 - 2 ** s) >>> 0)); break;
      case 'shlsub': w = Math.imul(gv, inv32((2 ** s - 1) >>> 0)); break;
    }
    out.m[i] = FULL; out.v[i] = w >>> 0;
  }
  finishGoal(out);
  return true;
}
