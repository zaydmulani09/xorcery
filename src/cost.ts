import { Program, SpaceConfig, firstResult } from './core/space';

export interface CostReport {
  length: number;
  depth: number;
  maxLive: number;
  constants: number;
  wideConstants: number;
}

export function costOf(cfg: SpaceConfig, prog: Program): CostReport {
  const r0 = firstResult(cfg);
  const L = prog.length;
  const depth = new Array<number>(L).fill(0);
  const lastUse = new Array<number>(L).fill(-1);
  const constsUsed = new Set<number>();
  for (let i = 0; i < L; i++) {
    const ins = prog[i];
    const operands = cfg.ops[ins.op].kind === 'unary' ? [ins.a] : [ins.a, ins.b];
    let d = 0;
    for (const v of operands) {
      if (v >= r0) { d = Math.max(d, depth[v - r0]); lastUse[v - r0] = i; }
      else if (v >= cfg.nInputs) constsUsed.add(cfg.consts[v - cfg.nInputs] >>> 0);
    }
    depth[i] = d + 1;
  }
  let maxLive = 0;
  for (let i = 0; i < L; i++) {
    let live = 0;
    for (let j = 0; j <= i; j++) if (lastUse[j] > i || j === i) live++;
    maxLive = Math.max(maxLive, live);
  }
  const wide = Array.from(constsUsed).filter((c) => c >= 0x1000 && c < 0xfffff000).length;
  return { length: L, depth: L ? depth[L - 1] : 0, maxLive, constants: constsUsed.size, wideConstants: wide };
}

export function dominates(a: CostReport, b: CostReport): boolean {
  const le = a.length <= b.length && a.depth <= b.depth && a.maxLive <= b.maxLive;
  const lt = a.length < b.length || a.depth < b.depth || a.maxLive < b.maxLive;
  return le && lt;
}

export function pareto<T>(items: T[], cost: (t: T) => CostReport): T[] {
  return items.filter((x) => !items.some((y) => y !== x && dominates(cost(y), cost(x))));
}
