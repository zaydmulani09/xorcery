import { CompiledSpec, compileSpec } from '../spec/compile';
import { opsForIds } from '../core/isa';
import { Program, SpaceConfig, evalProgram } from '../core/space';
import { makeSamples } from '../core/samples';
import { hash32 } from '../core/u32';
import { exprString } from '../core/program';
import { quickCheck } from '../gpu/verify';
import { AUDIT, Bank, BankOptions, BankStats, DEFAULT_BANK } from './bank';
import { BidirOptions, BidirSearch, BidirStats, DEFAULT_BIDIR } from './bidir';
import { exactGoal } from './goal';
import { extract } from './extract';

export const NSEM = 64;

export interface SemanticConfig {
  spec: string | CompiledSpec;
  opIds: string[];
  consts: number[];
  timeMs?: number;
  bank?: Partial<BankOptions>;
  search?: Partial<BidirOptions>;
  maxRounds?: number;
  seed?: number;
}

export interface SemanticRound {
  bank: BankStats;
  search: BidirStats;
  candidate: string | null;
  rejectedBy: number[] | null;
}

export interface SemanticResult {
  found: boolean;
  program: Program | null;
  cfg: SpaceConfig | null;
  L: number;
  expr: string | null;
  searchCost: number;
  rounds: SemanticRound[];
  cegisRejects: number;
  totalMs: number;
  bankMs: number;
  searchMs: number;
  extraConsts: number[];
  nSamples: number;
  timedOut: boolean;
  error?: string;
}

export interface SemanticEvents {
  onStatus?: (msg: string) => void;
  onRound?: (r: SemanticRound) => void;
}

const STRUCT = [
  0x100, 0x8000, 0x10000, 0x7fff, 0x80, 0xff00, 0x00ff00ff, 0xff00ff00, 0x0f0f0f0f, 0xf0f0f0f0, 0x33333333, 0xcccccccc,
  0x01010101, 0x80808080, 0x7f7f7f7f, 0xfefefefe,
];

export function semanticSamples(nInputs: number, seed = 1): Uint32Array[] {
  const base = makeSamples(nInputs, seed);
  const out = Array.from({ length: nInputs }, () => new Uint32Array(NSEM));
  const S = base.inputs[0].length;
  for (let i = 0; i < nInputs; i++) out[i].set(base.inputs[i].subarray(0, Math.min(S, NSEM)));
  for (let s = S; s < NSEM; s++) {
    const k = s - S;
    for (let i = 0; i < nInputs; i++) {
      const audit = s >= NSEM - AUDIT;
      let v: number;
      if (!audit && k < STRUCT.length) v = i === 0 ? STRUCT[k] : hash32(0x6a09e667 + k * 31 + i * 1009 + seed);
      else v = hash32((audit ? 0xbb67ae85 : 0x3c6ef372) + s * 0x9e3779b1 + i * 97 + seed * 7919);
      if (nInputs === 3 && i === 2 && !audit && k % 2 === 0) v = v & 31;
      out[i][s] = v >>> 0;
    }
  }
  return out;
}

export function runSemantic(config: SemanticConfig, events: SemanticEvents = {}): SemanticResult {
  const t0 = performance.now();
  const spec = typeof config.spec === 'string' ? compileSpec(config.spec) : config.spec;
  const ops = opsForIds(config.opIds);
  const pool = Array.from(new Set(config.consts.map((c) => c >>> 0)));
  const base: SpaceConfig = { nInputs: spec.nInputs, consts: pool, ops };
  const bankOpts: BankOptions = { ...DEFAULT_BANK, ...config.bank };
  const totalMs = config.timeMs ?? DEFAULT_BIDIR.timeMs + bankOpts.timeMs;
  const deadline = t0 + totalMs;
  const samples = semanticSamples(spec.nInputs, config.seed ?? 1);
  const result: SemanticResult = {
    found: false, program: null, cfg: null, L: 0, expr: null, searchCost: 0, rounds: [], cegisRejects: 0, totalMs: 0, bankMs: 0, searchMs: 0,
    extraConsts: [], nSamples: NSEM, timedOut: false,
  };
  const maxRounds = config.maxRounds ?? 12;
  let ceSlot = 0;
  for (let round = 0; round < maxRounds; round++) {
    const remaining = deadline - performance.now();
    if (remaining <= 50) { result.timedOut = true; break; }
    const targets = new Uint32Array(NSEM);
    for (let s = 0; s < NSEM; s++) targets[s] = spec.fn(samples[0][s], samples[1]?.[s] ?? 0, samples[2]?.[s] ?? 0) >>> 0;
    events.onStatus?.(round === 0 ? 'building the semantic bank' : `counterexample ${round}: rebuilding the semantic bank`);
    const bank = new Bank(ops, spec.nInputs, pool, samples, { ...bankOpts, timeMs: Math.min(bankOpts.timeMs, remaining * 0.5) });
    bank.build();
    result.bankMs += bank.stats.buildMs;
    events.onStatus?.(`bank: ${bank.count.toLocaleString('en-US')} distinct values; searching backward from the target`);
    const searchOpts: BidirOptions = { ...DEFAULT_BIDIR, ...config.search, timeMs: Math.max(10, deadline - performance.now()) };
    const search = new BidirSearch(bank, ops, searchOpts);
    const found = search.run(exactGoal(targets));
    result.searchMs += search.stats.ms;
    const rec: SemanticRound = { bank: { ...bank.stats }, search: { ...search.stats }, candidate: null, rejectedBy: null };
    result.rounds.push(rec);
    if (!found) {
      result.timedOut = search.stats.timedOut;
      events.onRound?.(rec);
      break;
    }
    const ext = extract(bank, base, found.node);
    if (!ext) { result.error = 'extraction failed'; events.onRound?.(rec); break; }
    const evalP = (t: number[]) => evalProgram(ext.cfg, ext.program, t);
    let sane = true;
    for (let s = 0; s < NSEM && sane; s++) {
      if (evalP([samples[0][s], samples[1]?.[s] ?? 0, samples[2]?.[s] ?? 0].slice(0, spec.nInputs)) !== targets[s]) sane = false;
    }
    rec.candidate = exprString(ext.cfg, ext.program);
    if (!sane) { result.error = `internal: candidate does not reproduce the samples: ${rec.candidate}`; events.onRound?.(rec); break; }
    const ce = quickCheck(ext.cfg, ext.program, spec, evalP);
    if (ce) {
      rec.rejectedBy = ce;
      result.cegisRejects++;
      events.onRound?.(rec);
      const slot = 32 + (ceSlot++ % (NSEM - 32 - AUDIT));
      for (let i = 0; i < spec.nInputs; i++) samples[i][slot] = (ce[i] ?? 0) >>> 0;
      continue;
    }
    events.onRound?.(rec);
    result.found = true;
    result.program = ext.program;
    result.cfg = ext.cfg;
    result.L = ext.program.length;
    result.expr = rec.candidate;
    result.searchCost = found.cost;
    result.extraConsts = ext.cfg.consts.filter((c) => !pool.includes(c));
    break;
  }
  result.totalMs = performance.now() - t0;
  return result;
}
