#!/usr/bin/env -S deno run --allow-all
import { runEngine, EngineResult } from '../src/engine';
import { GROUPS, OPS, OpGroup, Lang } from '../src/core/isa';
import { emitFunction } from '../src/core/program';
import { getGpu } from '../src/gpu/device';
import { PRESETS, DEFAULT_CONSTS, presetById } from '../src/presets';
import { selfTest } from '../src/gpu/selftest';
import { CoopResult, EngineMode, runCooperative } from '../src/portfolio';
import { BidirOptions } from '../src/semantic/bidir';

const args = Deno.args;
const VALUE_FLAGS = new Set(['ops', 'op', 'consts', 'len', 'lang', 'preset', 'engine', 'time', 'proof', 'only']);
const flag = (name: string): string | undefined => {
  const i = args.indexOf('--' + name);
  return i >= 0 ? args[i + 1] : undefined;
};
const has = (name: string): boolean => args.includes('--' + name);
const positional = args.filter((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--') && VALUE_FLAGS.has(args[i - 1].slice(2))));

if (has('help') || args.length === 0) {
  console.log(`xorcery: your GPU rediscovers bit hacks

usage: xorcery "<spec>" [--ops base,cmp] [--consts 0,1,31,-1] [--len 5] [--lang c] [--json]
       xorcery "<spec>" --engine exhaustive|semantic|bidirectional|cooperative [--time 20] [--proof 60] [--explain-search]
       xorcery "<spec>" --compare            exhaustive vs cooperative on the same spec
       xorcery --preset p18
       xorcery --bench [--engine cooperative] [--json] [--only p19,p24]
       xorcery --selftest

engines:
  exhaustive     the original engine: every dead-code-free program, shortest first (default)
  semantic       forward semantic bank only (observational equivalence), constants solved at the root
  bidirectional  semantic bank plus backward goal decomposition (no exhaustive phases)
  cooperative    exhaustive for cheap lengths, bidirectional for the rest, exhaustive again to prove minimality

spec: a C expression over 32-bit words, e.g. "(int)x < 0 ? -x : x"
op groups: ${GROUPS.map((g) => `${g.id} (${g.hint})`).join('; ')}`);
  Deno.exit(0);
}

const parseConst = (s: string): number => {
  s = s.trim();
  if (s.startsWith('-')) return -Number(s.slice(1)) >>> 0;
  return Number(s) >>> 0;
};

const fmt = (n: bigint | number) => n.toLocaleString('en-US');
const ms = (x: number) => (x < 1000 ? `${x.toFixed(0)} ms` : `${(x / 1000).toFixed(2)} s`);
const bigJson = (_: string, v: unknown) => (typeof v === 'bigint' ? v.toString() : v);

const gpu = has('cpu') ? null : await getGpu();
if (!has('json')) console.error(gpu ? `gpu: ${gpu.info.name || gpu.info.vendor || 'WebGPU device'}` : 'gpu: none (CPU fallback)');

if (has('selftest')) {
  if (!gpu) { console.error('no GPU'); Deno.exit(1); }
  const rep = await selfTest(gpu, true);
  console.log(JSON.stringify(rep, bigJson, 2));
  Deno.exit(rep.ok ? 0 : 1);
}

interface Job { name: string; id?: string; spec: string; opIds: string[]; consts: number[]; maxLen: number; textbook?: number }

const engineFlag = (flag('engine') ?? 'exhaustive') as EngineMode | 'bidirectional';
if (!['exhaustive', 'semantic', 'bidirectional', 'cooperative'].includes(engineFlag)) { console.error(`unknown engine ${engineFlag}`); Deno.exit(2); }
const semanticMs = Number(flag('time') ?? 20) * 1000;
const proofMs = Number(flag('proof') ?? 60) * 1000;

function opsOf(p: { ops?: string[]; groups?: OpGroup[] }): string[] {
  return p.ops ?? OPS.filter((o) => (p.groups ?? ['base']).includes(o.group)).map((o) => o.id);
}

function jobFromArgs(): Job {
  const presetId = flag('preset');
  if (presetId) {
    const p = presetById(presetId);
    if (!p) { console.error(`unknown preset ${presetId}; known: ${PRESETS.map((x) => x.id).join(' ')}`); Deno.exit(2); }
    return { name: p.name, id: p.id, spec: p.spec, opIds: opsOf(p), consts: p.consts ?? DEFAULT_CONSTS, maxLen: Number(flag('len') ?? p.maxLen ?? 5), textbook: p.size };
  }
  const spec = positional[0];
  if (!spec) { console.error('missing spec'); Deno.exit(2); }
  let opIds: string[];
  if (flag('op')) opIds = flag('op')!.split(',').map((s) => s.trim());
  else {
    const groups = (flag('ops') ?? 'base').split(',').map((s) => s.trim()) as OpGroup[];
    opIds = OPS.filter((o) => groups.includes(o.group)).map((o) => o.id);
  }
  const consts = (flag('consts') ?? '0,1,31,-1').split(',').filter(Boolean).map(parseConst);
  return { name: spec, spec, opIds, consts, maxLen: Number(flag('len') ?? 5) };
}

const enc = new TextEncoder();
const progressEvents = (quiet: boolean) => {
  let last = 0;
  return {
    onProgress: (p: { L: number; prefixDone: bigint; prefixTotal: bigint; evaluated: bigint; rate: number }) => {
      if (quiet) return;
      const now = performance.now();
      if (now - last < 200) return;
      last = now;
      const frac = p.prefixTotal > 0n ? (Number(p.prefixDone) / Number(p.prefixTotal)) * 100 : 0;
      Deno.stderr.writeSync(enc.encode(`\r  L=${p.L} ${frac.toFixed(1).padStart(5)}%  ${fmt(p.evaluated).padStart(16)} programs  ${(p.rate / 1e9).toFixed(2)} G/s   `));
    },
    onLengthDone: (e: { L: number; evaluated: bigint; elapsedMs: number }) => { if (!quiet) Deno.stderr.writeSync(enc.encode(`\r  L=${e.L} done: ${fmt(e.evaluated)} programs in ${ms(e.elapsedMs)}                    \n`)); },
    onVerifyProgress: (_s: unknown, d: bigint, t: bigint, pass: string) => {
      if (quiet) return;
      const now = performance.now();
      if (now - last < 200 && d < t) return;
      last = now;
      Deno.stderr.writeSync(enc.encode(`\r  verifying: ${pass} ${fmt(d)}/${fmt(t)}   `));
    },
    onStatus: (m: string) => { if (!quiet && (m.startsWith('kernel compiled') || m.startsWith('bank') || m.startsWith('counterexample'))) Deno.stderr.writeSync(enc.encode(`\r  ${m}\n`)); },
    onError: (m: string) => console.error('\n  ! ' + m),
    onPhase: (p: { name: string; running: boolean; ms: number; outcome: string }) => {
      if (quiet) return;
      Deno.stderr.writeSync(enc.encode(p.running ? `\r> ${p.name}\n` : `\r  ${p.outcome} (${ms(p.ms)})\n`));
    },
  };
};

async function runJob(job: Job, quiet: boolean): Promise<EngineResult> {
  const res = await runEngine({ spec: job.spec, opIds: job.opIds, consts: job.consts, maxLen: job.maxLen }, gpu, progressEvents(quiet));
  if (!quiet) Deno.stderr.writeSync(enc.encode('\r' + ' '.repeat(70) + '\r'));
  return res;
}

function searchOpts(engine: string): Partial<BidirOptions> | undefined {
  return engine === 'semantic' ? { backward: false } : undefined;
}

async function runCoop(job: Job, engine: string, quiet: boolean): Promise<CoopResult> {
  const mode: EngineMode = engine === 'cooperative' ? 'cooperative' : engine === 'exhaustive' ? 'exhaustive' : 'semantic';
  return runCooperative({ spec: job.spec, opIds: job.opIds, consts: job.consts, maxLen: job.maxLen, mode, semanticMs, proofMs, search: searchOpts(engine) }, gpu, progressEvents(quiet));
}

function verifyText(v: EngineResult['solutions'][0]['verify']): string {
  if (!v) return 'matches all samples (not verified)';
  if (v.mismatches) return 'REJECTED';
  return v.mode === 'exhaustive' ? `proved on all ${fmt(v.checked)} inputs (${v.backend})` : `verified on ${fmt(v.checked)} inputs (not exhaustive, ${v.backend})`;
}

const MIN_TEXT: Record<string, string> = {
  proved: 'minimal (proved)',
  'proved-pool': 'minimal with the constant pool',
  'upper-bound': 'upper bound (shorter lengths not fully searched)',
  none: 'no result',
};

function coopJson(job: Job, r: CoopResult) {
  const s = r.best;
  return {
    spec: job.spec, preset: job.id ?? null, ops: job.opIds, consts: job.consts, maxLen: job.maxLen, engine: r.mode,
    gpu: gpu?.info ?? null,
    found: !!s, length: s?.L ?? null, expr: s?.expr ?? null, foundBy: r.foundBy,
    correctness: r.correctness, minimality: r.minimality, minimalityNote: r.minimalityNote, shorterRuledOut: r.shorterRuledOut,
    totalMs: r.totalMs, evaluated: r.evaluated.toString(), phases: r.phases, cost: r.cost,
    semantic: r.semantic ? {
      found: r.semantic.found, L: r.semantic.L, totalMs: r.semantic.totalMs, bankMs: r.semantic.bankMs, searchMs: r.semantic.searchMs,
      cegisRejects: r.semantic.cegisRejects, extraConsts: r.semantic.extraConsts, samples: r.semantic.nSamples,
      rounds: r.semantic.rounds.map((x) => ({ bank: x.bank, search: x.search, candidate: x.candidate, rejectedBy: x.rejectedBy })),
    } : null,
    solution: s ? {
      program: s.program, consts: s.cfg.consts,
      c: emitFunction(s.cfg, s.program, 'c'), rust: emitFunction(s.cfg, s.program, 'rust'), js: emitFunction(s.cfg, s.program, 'js'), wgsl: emitFunction(s.cfg, s.program, 'wgsl'),
      verify: s.verify ? { ...s.verify, checked: s.verify.checked.toString(), passes: s.verify.passes.map((p) => ({ name: p.name, count: p.count.toString() })) } : null,
    } : null,
    error: r.error ?? null,
  };
}

function explain(r: CoopResult): void {
  console.log('\nsearch:');
  for (const p of r.phases) console.log(`  ${p.name.padEnd(34)} ${ms(p.ms).padStart(9)}  ${p.outcome}`);
  const sem = r.semantic;
  if (sem) {
    for (const [i, rd] of sem.rounds.entries()) {
      const b = rd.bank, s = rd.search;
      console.log(`  round ${i + 1}: bank ${fmt(b.entries)} values (complete to cost ${b.completeCost}${b.truncated ? ', truncated by budget' : ''}) from ${fmt(b.candidates)} candidates, ${fmt(b.duplicates)} merged, ${b.collisionsSplit} split by audit samples, built in ${ms(b.buildMs)}`);
      console.log(`           backward: ${fmt(s.nodes)} goals, cost reached ${s.costReached}, ${fmt(s.exactHits)}/${fmt(s.exactLookups)} exact hits, ${fmt(s.kbHits)} partial-goal hits (${fmt(s.kbIndexed)} indexed, ${fmt(s.kbScans)} scans), ${fmt(s.constGoalHits + s.constMatchHits + s.rootScanHits)} constants solved`);
      console.log(`           pruned: ${fmt(s.prunedBits)} by known bits, ${fmt(s.prunedRange)} by ranges, ${fmt(s.infeasible)} infeasible per sample, ${fmt(s.bounded)} by the bank lower bound, ${fmt(s.memoHits)} memo hits, ${fmt(s.rejectedLossy)} lossy matches rejected${s.timedOut ? '; budget spent' : ''}`);
      if (rd.candidate) console.log(`           candidate ${rd.candidate}${rd.rejectedBy ? ` rejected at (${rd.rejectedBy.join(', ')})` : ''}`);
    }
  }
  if (r.cost) console.log(`  cost: ${r.cost.length} instructions, dependency depth ${r.cost.depth}, ${r.cost.maxLive} values live at most, ${r.cost.constants} constants`);
}

function printCoop(job: Job, r: CoopResult): void {
  const s = r.best;
  if (!s) {
    console.log(r.error ? `error: ${r.error}` : `no program found (${r.minimalityNote || 'budget spent'})`);
    if (has('explain-search')) explain(r);
    return;
  }
  console.log(`\n${s.L} instruction${s.L > 1 ? 's' : ''}:  ${s.expr}`);
  console.log(`${verifyText(s.verify)} · found by ${r.foundBy} search · ${MIN_TEXT[r.minimality]}${r.minimalityNote ? ` (${r.minimalityNote})` : ''} · ${ms(r.totalMs)}`);
  if (has('explain-search')) explain(r);
  console.log('\n' + emitFunction(s.cfg, s.program, (flag('lang') ?? 'c') as Lang));
}

if (has('bench')) {
  const only = flag('only')?.split(',');
  const jobs = PRESETS.filter((p) => !only || only.includes(p.id));
  if (engineFlag === 'exhaustive' && !has('json')) {
    const rows = ['| preset | textbook | found | program | programs tried | search | check |', '|---|---:|---:|---|---:|---:|---|'];
    for (const p of jobs) {
      const job: Job = { name: p.name, spec: p.spec, opIds: opsOf(p), consts: p.consts ?? DEFAULT_CONSTS, maxLen: Math.min(Number(flag('len') ?? p.maxLen ?? 5), p.hard ? 4 : 8), textbook: p.size };
      console.error(`\n${p.name}`);
      const res = await runJob(job, false);
      const s = res.solutions[0];
      rows.push(`| ${p.name} | ${p.size ?? ''} | ${s ? res.L : `none ≤ ${job.maxLen}`} | ${s ? '`' + s.expr + '`' : ''} | ${fmt(res.evaluated)} | ${ms(res.searchMs)} | ${s ? verifyText(s.verify) : ''} |`);
    }
    console.log('\n' + rows.join('\n'));
    console.log(`\nxorcery on ${gpu?.info.name || 'CPU'}`);
    Deno.exit(0);
  }
  const out: unknown[] = [];
  const rows = ['| preset | textbook | found | program | found by | correctness | minimality | time |', '|---|---:|---:|---|---|---|---|---:|'];
  for (const p of jobs) {
    const job: Job = { name: p.name, id: p.id, spec: p.spec, opIds: opsOf(p), consts: p.consts ?? DEFAULT_CONSTS, maxLen: Number(flag('len') ?? p.maxLen ?? 5), textbook: p.size };
    if (!has('json')) console.error(`\n${p.name}`);
    const r = await runCoop(job, engineFlag, has('json'));
    out.push(coopJson(job, r));
    const s = r.best;
    rows.push(`| ${p.name} | ${p.size ?? ''} | ${s ? s.L : 'none'} | ${s ? '`' + s.expr + '`' : ''} | ${r.foundBy ?? ''} | ${r.correctness} | ${r.minimality} | ${ms(r.totalMs)} |`);
  }
  if (has('json')) console.log(JSON.stringify({ engine: engineFlag, gpu: gpu?.info ?? null, results: out }, bigJson, 2));
  else { console.log('\n' + rows.join('\n')); console.log(`\nxorcery (${engineFlag}) on ${gpu?.info.name || 'CPU'}`); }
  Deno.exit(0);
}

const job = jobFromArgs();
if (!has('json')) console.error(`spec: ${job.spec}\nops: ${job.opIds.join(' ')}\nconsts: ${job.consts.map((c) => (c >= 0xfffff000 ? String(c - 0x100000000) : c >= 1024 ? '0x' + c.toString(16) : String(c))).join(', ')}\nmax length: ${job.maxLen}\nengine: ${has('compare') ? 'exhaustive vs cooperative' : engineFlag}`);

if (has('compare')) {
  const a = await runCoop(job, 'exhaustive', has('json'));
  const b = await runCoop(job, 'cooperative', has('json'));
  if (has('json')) { console.log(JSON.stringify({ exhaustive: coopJson(job, a), cooperative: coopJson(job, b) }, bigJson, 2)); Deno.exit(0); }
  const line = (name: string, r: CoopResult) => `${name.padEnd(12)} ${r.best ? `${r.best.L} instr  ${r.best.expr}` : 'none'}  ·  ${ms(r.totalMs)}  ·  ${r.correctness}  ·  ${MIN_TEXT[r.minimality]}`;
  console.log('\n' + line('exhaustive', a));
  console.log(line('cooperative', b));
  if (a.totalMs > 0 && b.best) console.log(`speedup: ${(a.best ? a.totalMs / b.totalMs : NaN).toFixed(1)}x${a.best ? '' : ' (exhaustive found nothing within its max length)'}`);
  Deno.exit(0);
}

if (engineFlag !== 'exhaustive' || has('explain-search')) {
  const r = await runCoop(job, engineFlag, has('json'));
  if (has('json')) console.log(JSON.stringify(coopJson(job, r), bigJson, 2));
  else printCoop(job, r);
  Deno.exit(r.best ? 0 : 1);
}

const res = await runJob(job, has('json'));
if (has('json')) {
  console.log(JSON.stringify({
    spec: job.spec, ops: job.opIds, consts: job.consts, maxLen: job.maxLen,
    gpu: gpu?.info ?? null,
    length: res.L, evaluated: res.evaluated.toString(), searchMs: res.searchMs, verifyMs: res.verifyMs, exhausted: res.exhausted, error: res.error ?? null,
    solutions: res.solutions.map((s) => ({
      expr: s.expr, program: s.program,
      consts: s.cfg.consts, synthesized: s.synthesized,
      c: emitFunction(s.cfg, s.program, 'c'), rust: emitFunction(s.cfg, s.program, 'rust'), js: emitFunction(s.cfg, s.program, 'js'), wgsl: emitFunction(s.cfg, s.program, 'wgsl'),
      verify: s.verify ? { ...s.verify, checked: s.verify.checked.toString(), passes: s.verify.passes.map((p) => ({ name: p.name, count: p.count.toString() })) } : null,
    })),
  }, null, 2));
} else if (res.solutions.length) {
  const s = res.solutions[0];
  console.log(`\n${res.L} instruction${res.L > 1 ? 's' : ''}:  ${s.expr}`);
  console.log(`${verifyText(s.verify)} · ${fmt(res.evaluated)} programs searched in ${ms(res.searchMs)}`);
  if (res.solutions.length > 1) console.log('alternatives: ' + res.solutions.slice(1).map((a) => a.expr).join(' | '));
  console.log('\n' + emitFunction(s.cfg, s.program, (flag('lang') ?? 'c') as Lang));
} else {
  console.log(res.error ? `error: ${res.error}` : `no program of length ≤ ${job.maxLen} computes this with the chosen ops and constants (${fmt(res.evaluated)} tried in ${ms(res.searchMs)})`);
  Deno.exit(1);
}
