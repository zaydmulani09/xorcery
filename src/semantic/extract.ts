import { Instr, Program, SpaceConfig } from '../core/space';
import { Bank, KIND_CONST, KIND_INPUT } from './bank';

export type PNode =
  | { t: 'e'; id: number }
  | { t: 'c'; c: number }
  | { t: 'op'; op: number; a: PNode; b: PNode | null };

interface RawInstr { op: number; a: string; b: string | null }

export function extract(bank: Bank, base: SpaceConfig, root: PNode): { program: Program; cfg: SpaceConfig } | null {
  const instrs: RawInstr[] = [];
  const index = new Map<string, string>();
  const entryKey = new Map<number, string>();
  const inProgress = new Set<number>();
  const extraConsts: number[] = [];
  const ops = base.ops;

  const subIdx = ops.findIndex((o) => o.id === 'sub');
  const instr = (op: number, a: string, b: string | null): string => {
    if (subIdx >= 0 && ops[op].id === 'add' && b !== null) {
      const big = (r: string) => r[0] === 'k' && Number(r.slice(1)) >= 0x80000000 && Number(r.slice(1)) !== 0x80000000;
      if (big(b) || big(a)) {
        const [x, k] = big(b) ? [a, b] : [b, a];
        return instr(subIdx, x, constRef(-Number(k.slice(1)) >>> 0));
      }
    }
    if (b !== null && ops[op].kind === 'comm' && b < a) [a, b] = [b, a];
    const key = `${op}:${a},${b ?? ''}`;
    const ex = index.get(key);
    if (ex) return ex;
    const ref = 'n' + instrs.length;
    instrs.push({ op, a, b });
    index.set(key, ref);
    return ref;
  };
  const constRef = (c: number): string => {
    c >>>= 0;
    if (!base.consts.includes(c) && !extraConsts.includes(c)) extraConsts.push(c);
    return 'k' + c;
  };
  const ofEntry = (e: number): string => {
    const known = entryKey.get(e);
    if (known) return known;
    const kind = bank.op[e];
    let ref: string;
    if (kind === KIND_INPUT) ref = 'i' + bank.val[e];
    else if (kind === KIND_CONST) ref = constRef(bank.val[e]);
    else {
      if (inProgress.has(e) || inProgress.size > 512) throw new Error('cyclic bank entry');
      inProgress.add(e);
      const a = ofEntry(bank.a[e]);
      const b = ops[kind].kind === 'unary' ? null : ofEntry(bank.b[e]);
      inProgress.delete(e);
      ref = instr(kind, a, b);
    }
    entryKey.set(e, ref);
    return ref;
  };
  const walk = (n: PNode): string => {
    if (n.t === 'e') return ofEntry(n.id);
    if (n.t === 'c') return constRef(n.c);
    const a = walk(n.a);
    const b = n.b ? walk(n.b) : null;
    return instr(n.op, a, b);
  };
  let rootRef: string;
  try { rootRef = walk(root); } catch { return null; }
  if (!rootRef.startsWith('n') || instrs.length === 0) return null;
  if (rootRef !== 'n' + (instrs.length - 1)) return null;

  const consts = [...base.consts.map((c) => c >>> 0), ...extraConsts];
  const nIn = base.nInputs, K = consts.length;
  const val = (r: string): number => {
    if (r[0] === 'i') return Number(r.slice(1));
    if (r[0] === 'k') return nIn + consts.indexOf(Number(r.slice(1)));
    return nIn + K + Number(r.slice(1));
  };
  const program: Program = instrs.map((x): Instr => ({ op: x.op, a: val(x.a), b: x.b === null ? 0 : val(x.b) }));
  return { program, cfg: { nInputs: nIn, consts, ops } };
}

export function nodeSize(n: PNode): number {
  return n.t === 'op' ? 1 + nodeSize(n.a) + (n.b ? nodeSize(n.b) : 0) : 0;
}
