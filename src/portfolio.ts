import { EngineConfig, EngineEvents, EngineResult, Solution, buildConfig, runEngine } from './engine';
import { compileSpec } from './spec/compile';
import { Space, SpaceConfig, deadCodeFreeCount } from './core/space';
import { exprString } from './core/program';
import { Gpu } from './gpu/device';
import { VerifyReport, verifyProgram } from './gpu/verify';
import { verifyOnCpu } from './cpuverify';
import { SemanticEvents, SemanticResult, runSemantic } from './semantic/engine';
import { BankOptions } from './semantic/bank';
import { BidirOptions } from './semantic/bidir';
import { CostReport, costOf } from './cost';

export type EngineMode = 'exhaustive' | 'semantic' | 'cooperative';

export type Correctness = 'proved' | 'verified' | 'screened' | 'none';
export type Minimality = 'proved' | 'proved-pool' | 'upper-bound' | 'none';

export interface CoopConfig extends EngineConfig {
  mode: EngineMode;
  semanticMs?: number;
  cheapMs?: number;
  proofMs?: number;
  rate?: number;
  bank?: Partial<BankOptions>;
  search?: Partial<BidirOptions>;
}

export interface Phase {
  name: string;
  ms: number;
  outcome: string;
}

export interface CoopResult {
  mode: EngineMode;
  best: Solution | null;
  foundBy: 'exhaustive' | 'semantic' | null;
  correctness: Correctness;
  minimality: Minimality;
  minimalityNote: string;
  shorterRuledOut: number;
  phases: Phase[];
  exhaustiveRuns: EngineResult[];
  semantic: SemanticResult | null;
  cost: CostReport | null;
  evaluated: bigint;
  totalMs: number;
  error?: string;
}

export interface CoopEvents extends EngineEvents, SemanticEvents {
  onPhase?: (p: Phase & { running: boolean }) => void;
}

export function correctnessOf(rep: VerifyReport | undefined): Correctness {
  if (!rep) return 'none';
  if (rep.mismatches > 0 || !rep.complete) return 'none';
  return rep.mode === 'exhaustive' ? 'proved' : 'verified';
}

export function estimateMs(counts: bigint[], upTo: number, rate: number): number {
  let total = 0n;
  for (let L = 1; L <= upTo && L <= counts.length; L++) total += counts[L - 1];
  return (Number(total) / rate) * 1000;
}

export async function verifySolution(gpu: Gpu | null, sol: Solution, specSrc: string, signal: AbortSignal | undefined, events: EngineEvents): Promise<VerifyReport> {
  const spec = compileSpec(specSrc);
  if (gpu) {
    const rep = await verifyProgram({ gpu, cfg: sol.cfg, program: sol.program, spec, signal, onProgress: (d, t, p) => events.onVerifyProgress?.(sol, d, t, p) });
    if (!rep.unreliable) return rep;
    events.onError?.('GPU spot check failed; verifying on the CPU instead');
  }
  return verifyOnCpu({ cfg: sol.cfg, program: sol.program, spec, signal, onProgress: (d, t, p) => events.onVerifyProgress?.(sol, d, t, p) });
}

function usesOnlyPool(base: SpaceConfig, sol: Solution): boolean {
  const n = sol.cfg.nInputs;
  const extra = new Set<number>();
  sol.cfg.consts.forEach((c, i) => { if (!base.consts.includes(c)) extra.add(n + i); });
  if (extra.size === 0) return true;
  const L = sol.program.length;
  for (let i = 0; i < L; i++) {
    const ins = sol.program[i];
    const unary = sol.cfg.ops[ins.op].kind === 'unary';
    const reads = extra.has(ins.a) || (!unary && extra.has(ins.b));
    if (reads && i !== L - 1) return false;
  }
  const lastExtras = new Set<number>();
  const last = sol.program[L - 1];
  if (extra.has(last.a)) lastExtras.add(last.a);
  if (sol.cfg.ops[last.op].kind !== 'unary' && extra.has(last.b)) lastExtras.add(last.b);
  return lastExtras.size <= 1;
}

export async function runCooperative(config: CoopConfig, gpu: Gpu | null, events: CoopEvents = {}, signal?: AbortSignal): Promise<CoopResult> {
  const t0 = performance.now();
  const spec = compileSpec(config.spec);
  const base = buildConfig(spec, config.opIds, config.consts);
  const maxLen = Math.max(1, Math.min(8, config.maxLen | 0));
  const space = new Space(base, maxLen);
  const counts: bigint[] = [];
  for (let L = 1; L <= maxLen; L++) counts.push(deadCodeFreeCount(space, L));
  const rate = config.rate ?? (gpu ? 3e9 : 3e6);
  const res: CoopResult = {
    mode: config.mode, best: null, foundBy: null, correctness: 'none', minimality: 'none', minimalityNote: '', shorterRuledOut: 0,
    phases: [], exhaustiveRuns: [], semantic: null, cost: null, evaluated: 0n, totalMs: 0,
  };
  const phase = async <T>(name: string, fn: () => Promise<T> | T, outcome: (r: T) => string): Promise<T> => {
    const ts = performance.now();
    events.onPhase?.({ name, ms: 0, outcome: '', running: true });
    const r = await fn();
    const p = { name, ms: performance.now() - ts, outcome: outcome(r) };
    res.phases.push(p);
    events.onPhase?.({ ...p, running: false });
    return r;
  };
  const exhaustive = (upTo: number, label: string) => phase(label, () => runEngine({ ...config, maxLen: upTo }, gpu, events, signal), (r) => {
    res.exhaustiveRuns.push(r);
    res.evaluated += r.evaluated;
    if (r.solutions.length) return `found length ${r.L}: ${r.solutions[0].expr}`;
    if (r.exhausted) return `no program of length <= ${upTo}`;
    return r.error ?? (r.aborted ? 'stopped' : 'no result');
  });
  const settle = (): void => {
    const sol = res.best;
    if (!sol) return;
    if (res.shorterRuledOut >= sol.L - 1) {
      const pool = usesOnlyPool(base, sol);
      res.minimality = pool ? 'proved' : 'proved-pool';
      res.minimalityNote = pool
        ? `every program of length < ${sol.L} over these ops and constants was tried`
        : `no program of length < ${sol.L} exists with the constant pool; this one uses synthesized constants, and shorter programs with other constants were not ruled out`;
      return;
    }
    res.minimality = 'upper-bound';
    res.minimalityNote = res.shorterRuledOut > 0
      ? `lengths <= ${res.shorterRuledOut} were searched exhaustively; ${res.shorterRuledOut + 1}${sol.L - 1 > res.shorterRuledOut + 1 ? `-${sol.L - 1}` : ''} not`
      : 'shorter lengths were not searched exhaustively';
  };
  const takeExhaustive = (r: EngineResult): boolean => {
    if (!r.solutions.length) return false;
    const s = r.solutions[0];
    res.best = s;
    res.foundBy = 'exhaustive';
    res.correctness = correctnessOf(s.verify);
    res.minimality = 'proved';
    res.shorterRuledOut = r.L - 1;
    res.minimalityNote = `every program of length < ${r.L} over these ops and constants was tried`;
    return true;
  };

  try {
    if (config.mode === 'exhaustive') {
      const r = await exhaustive(maxLen, 'exhaustive search');
      if (!takeExhaustive(r) && r.exhausted) { res.shorterRuledOut = maxLen; res.minimalityNote = `no program of length <= ${maxLen} exists`; }
      if (r.error) res.error = r.error;
      return res;
    }

    let cheapLen = 0;
    if (config.mode === 'cooperative') {
      const cheapMs = config.cheapMs ?? 1500;
      for (let L = 1; L <= maxLen; L++) if (estimateMs(counts, L, rate) <= cheapMs) cheapLen = L;
      if (cheapLen > 0) {
        const r = await exhaustive(cheapLen, `exhaustive, lengths 1-${cheapLen}`);
        if (takeExhaustive(r)) return res;
        if (r.error) { res.error = r.error; return res; }
        if (r.aborted || signal?.aborted) return res;
        if (r.exhausted) res.shorterRuledOut = cheapLen;
      }
    }

    const sem = await phase('semantic + bidirectional search', () => runSemantic({
      spec, opIds: config.opIds, consts: config.consts, timeMs: config.semanticMs ?? 20000, bank: config.bank, search: config.search,
    }, events), (r) => r.found ? `found length ${r.L}: ${r.expr}` : r.timedOut ? 'budget spent, nothing found' : (r.error ?? 'nothing found'));
    res.semantic = sem;
    if (signal?.aborted) return res;

    if (sem.found && sem.program && sem.cfg) {
      const sol: Solution = { program: sem.program, L: sem.L, expr: exprString(sem.cfg, sem.program), cfg: sem.cfg, synthesized: sem.extraConsts.length > 0 };
      events.onCandidate?.(sol);
      const rep = await phase('verify', () => verifySolution(gpu, sol, config.spec, signal, events), (r) => r.mismatches ? `REJECTED at ${r.counterexamples[0]?.join(', ')}` : r.mode === 'exhaustive' ? `proved on all ${r.checked} inputs` : `verified on ${r.checked} inputs`);
      sol.verify = rep;
      if (rep.mismatches > 0) sol.rejected = rep.counterexamples[0];
      events.onVerified?.(sol);
      if (rep.mismatches === 0 && rep.complete) {
        res.best = sol;
        res.foundBy = 'semantic';
        res.correctness = correctnessOf(rep);
        settle();
      }
    }

    const proofMs = config.proofMs ?? 60000;
    const target = res.best ? res.best.L - 1 : maxLen;
    if (config.mode === 'cooperative' && target > res.shorterRuledOut && target >= 1) {
      const est = estimateMs(counts.length >= target ? counts : (() => { const sp = new Space(base, target); const c: bigint[] = []; for (let L = 1; L <= target; L++) c.push(deadCodeFreeCount(sp, L)); return c; })(), target, rate);
      if (est <= proofMs) {
        const r = await exhaustive(target, res.best ? `exhaustive proof, lengths 1-${target}` : `exhaustive, lengths 1-${target}`);
        if (r.solutions.length) {
          takeExhaustive(r);
        } else if (r.exhausted) {
          res.shorterRuledOut = target;
          if (res.best) settle();
          else res.minimalityNote = `no program of length <= ${target} exists`;
        }
      } else {
        res.phases.push({ name: 'exhaustive proof', ms: 0, outcome: `skipped: estimated ${(est / 1000).toFixed(0)} s exceeds the ${(proofMs / 1000).toFixed(0)} s budget` });
      }
    }
    return res;
  } catch (e) {
    res.error = String((e as Error).message ?? e);
    return res;
  } finally {
    if (res.best) res.cost = costOf(res.best.cfg, res.best.program);
    res.totalMs = performance.now() - t0;
  }
}
