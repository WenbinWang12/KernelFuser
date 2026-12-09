// Compact ledger of one Q/K-normalization census receipt (schema fusionagent-e1-qknorm-forward-v1).
//
//   node experiments/whole_model/analysis/census_ledger.js <gpu label> <receipt.json> [override receipt ...] > ledger.json
//
// The override receipts replace, model by model, the rows of the main receipt: the H100 and H200
// censuses of 2026-10-13 carry Qwen3-1.7B with 32 query heads, and the paper uses the 2026-10-20
// rerun with the released geometry (16 query heads).  Nothing is recomputed here; each arm is
// reduced to the median of its per-round p50.
const fs = require('fs');

const median = xs => {
  if (!xs.length || xs.some(x => !Number.isFinite(x))) throw new Error('missing or non-finite latency');
  const a = [...xs].sort((x, y) => x - y), n = a.length;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
};
const armMs = (timing, key) => median(timing[key].rounds.map(r => r.stats.p50_ms));
// The paired arm reports one ratio per round; the receipt's own summary is the median of those.
const pairRatio = pair => median(pair.rounds.map(r => r.ratio));

// Worst value over the seeds of one correctness block, and whether every seed passed.
const corr = (block, arm) => {
  const seeds = (block || {}).seeds || [];
  const vals = seeds.map(s => (s[arm] || {}).relative_l2).filter(Number.isFinite);
  return { rel_l2_max: vals.length ? Math.max(...vals) : null,
    pass: seeds.length > 0 && seeds.every(s => (s[arm] || {}).pass) };
};

function rowsOf(path) {
  const d = JSON.parse(fs.readFileSync(path, 'utf8').replace(/^﻿/, ''));
  const out = {};
  for (const [model, m] of Object.entries(d.models || {})) {
    out[model] = (m.rows || []).map(r => ({
      model, Hq: m.geometry.Hq, Hkv: m.geometry.Hkv, D: m.geometry.D,
      S: r.S, causal: !!r.causal, status: r.status,
      gate_pass: !!(r.publication_gate || {}).pass,
      errors: (r.errors || []).length,
      torchinductor_status: r.torchinductor_status,
      torchdynamo_reset_before_compile: !!r.torchdynamo_reset_before_compile,
      // correctness against the FP32 oracle, before any timing is kept
      fp32_candidate_rel_l2_max: corr(r.correctness, 'candidate').rel_l2_max,
      fp32_candidate_pass: corr(r.correctness, 'candidate').pass,
      bf16_candidate_rel_l2_max: corr(r.bf16_correctness, 'candidate').rel_l2_max,
      bf16_candidate_pass: corr(r.bf16_correctness, 'candidate').pass,
      bf16_baseline_rel_l2_max: corr(r.bf16_correctness, 'baseline').rel_l2_max,
      bf16_baseline_pass: corr(r.bf16_correctness, 'baseline').pass,
      compiled_rel_l2_max: corr(r.torchinductor_correctness, 'compiled_vs_fp32').rel_l2_max,
      compiled_pass: corr(r.torchinductor_correctness, 'compiled_vs_fp32').pass,
      t_G: armMs(r.timing, 't_G_attention_only'),          // anchor alone
      t_B: armMs(r.timing, 't_F_unfused'),                 // anchor after a separate norm kernel
      t_F: armMs(r.timing, 't_F_fused'),                   // fused
      t_norm_only: armMs(r.timing, 't_B_norm'),
      t_compiled: armMs(r.timing, 'torchinductor_compiled'),
      t_vendor: armMs(r.timing, 'vendor_sdpa'),
      pair_ratio: pairRatio(r.timing.t_F_pair),
      retest_ratio: r.timing.t_F_retest ? pairRatio(r.timing.t_F_retest) : null,
    }));
  }
  return { meta: { source_hash: d.source_hash, environment: d.environment, created_utc: d.created_utc }, out };
}

const [gpu, main, ...overrides] = process.argv.slice(2);
if (!gpu || !main) throw new Error('usage: census_ledger.js <gpu label> <receipt.json> [override ...]');
const base = rowsOf(main);
const byModel = base.out;
const replaced = [];
for (const o of overrides) {
  const r = rowsOf(o);
  for (const [model, rows] of Object.entries(r.out)) {
    if (byModel[model] && byModel[model].length !== rows.length)
      throw new Error(`${model}: override has ${rows.length} rows, receipt has ${byModel[model].length}`);
    replaced.push(`${model} <- ${o}`);
    byModel[model] = rows;
  }
}
const rows = [];
for (const model of Object.keys(byModel)) for (const r of byModel[model]) rows.push({ gpu, ...r });
process.stdout.write(JSON.stringify({ gpu, source: main, overrides: replaced, meta: base.meta, n: rows.length, rows }) + '\n');
console.error(`${gpu}: ${rows.length} rows from ${main}${replaced.length ? ' (' + replaced.join(', ') + ')' : ''}`);
