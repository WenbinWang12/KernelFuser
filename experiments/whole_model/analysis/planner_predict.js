// Wrong predictions of the performance-gate verdict in the Q/K-normalization census (Table "tab:planner").
//
//   node experiments/whole_model/analysis/planner_predict.js results/normalization_census/{a100,a800,h100,h200}.json
//        [--eps 0] [--json out.json] [--csv out.csv]
//
// Every ledger is one GPU, 144 configurations (results/normalization_census/, built by census_ledger.js from the
// receipts of src/e1_qk_publication_v3.py).  No timing is recomputed: the ledgers hold the measured arm medians.
//
// Verdicts (eps = the margin; default 0, the break-even verdict):
//   vs same anchor     keep  <=>  t_B / t_F > 1 + eps      t_B = the same anchor after a separate norm
//   vs best unfused    keep  <=>  t_U / t_F > 1 + eps      t_U = min(t_B, torch.compile, vendor SDPA)
// Policies predict the verdict without timing the fused kernel:
//   cost model         t_F_hat = t_G * (1 + c_hat),  c = t_F / t_G - 1
//                      same GPU : c_hat = median of c over the OTHER models at the same sequence
//                                 length, causal mode and head dimension
//                      other GPU: the same median, taken on another GPU's ledger
//   anchor rule        keep <=> the anchor alone already beats the comparison arm (overhead ignored)
//   length threshold   keep <=> S <= S*, with S* learned on the other models of this GPU
//   always / never fuse
//
// With these defaults the four ledgers give every cell of the table, the counts in the text ("98 ... 108 ... 100",
// "46, 36, and 44", "120 of 126", "31 errors", "37 errors on A100") and 560 of 576 right against the fastest
// unfused implementation.  One cell differs: A800 against the fastest unfused implementation with priors from
// H100 gives 6 here, the table prints 7.
const fs = require('fs');

const args = process.argv.slice(2);
let eps = 0, jsonOut = null, csvOut = null, SCOPE_ARG = 'shapeD', ANCHOR_ARG = 'paired', SCOPE = 'shapeD', predEps = null;
const files = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--eps') eps = Number(args[++i]);
  else if (args[i] === '--scope') SCOPE_ARG = args[++i];
  else if (args[i] === '--pred-eps') predEps = Number(args[++i]);
  else if (args[i] === '--anchor-verdict') ANCHOR_ARG = args[++i];
  else if (args[i] === '--json') jsonOut = args[++i];
  else if (args[i] === '--csv') csvOut = args[++i];
  else files.push(args[i]);
}
const median = xs => {
  const a = [...xs].sort((x, y) => x - y), n = a.length;
  if (!n) throw new Error('median of nothing');
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
};

SCOPE = SCOPE_ARG;
if (predEps === null) predEps = eps;
const ledgers = {};
for (const f of files) {
  const d = JSON.parse(fs.readFileSync(f, 'utf8'));
  for (const r of d.rows) {
    const unfused = { anchor_after_separate_norm: r.t_B, torch_compile: r.t_compiled, vendor_sdpa: r.t_vendor };
    r.fastest_unfused = Object.keys(unfused).reduce((a, b) => (unfused[a] <= unfused[b] ? a : b));
    r.t_U = unfused[r.fastest_unfused];
    r.c = r.t_F / r.t_G - 1;
    // Against the same anchor the census measures the two arms paired and interleaved, and retests
    // every configuration whose ratio exceeds 1.01; 'separate' instead divides the two independently
    // captured arm medians, as the comparison against the other unfused implementations must.
    r.keep_anchor = ANCHOR_ARG === 'separate' ? r.t_B / r.t_F > 1 + eps
      : ANCHOR_ARG === 'paired_both' ? r.pair_ratio > 1 + eps && (r.retest_ratio === null || r.retest_ratio > 1 + eps)
        : r.pair_ratio > 1 + eps;
    r.keep_fastest = r.t_U / r.t_F > 1 + eps;
    r.headroom_anchor = r.t_B / r.t_G;   // what the fusion could win if it were free
    r.headroom_fastest = r.t_U / r.t_G;
  }
  ledgers[d.gpu] = d.rows;
}

// c_hat for each row: the median fusion overhead of the other models, on the ledger named `from`.
// SCOPE 'shapeD' (the default) matches the other models at the same sequence length,
// causal mode and head dimension; 'shape' drops the head dimension, 'S' the causal mode, 'global'
// takes the median over all of their configurations, and 'family' pools the other model family.
const cHat = (rows, from) => rows.map(r => {
  const fam = m => m.split('-')[0];
  const sameGroup = SCOPE === 'family' ? (x => fam(x.model) !== fam(r.model)) : (x => x.model !== r.model);
  const shapeOk = x => SCOPE === 'shapeD' ? (x.S === r.S && x.causal === r.causal && x.D === r.D) : SCOPE === 'global' ? true : SCOPE === 'S' ? x.S === r.S : SCOPE === 'causal' ? x.causal === r.causal : (x.S === r.S && x.causal === r.causal);
  const pool = from.filter(x => sameGroup(x) && shapeOk(x));
  return median((pool.length ? pool : from.filter(sameGroup)).map(x => x.c));
});

// S* learned on the other models: the threshold (one of the measured lengths, or none/all) that
// makes the fewest mistakes there.  Leave one model out, and on a tie keep the smallest threshold,
// the conservative one, which the candidate list visits first.
function lengthThreshold(rows, key) {
  const S = [...new Set(rows.map(r => r.S))].sort((a, b) => a - b);
  const cands = [0, ...S];
  return rows.map(r => {
    const other = rows.filter(x => x.model !== r.model);
    let best = cands[0], bestErr = Infinity;
    for (const s of cands) {
      const err = other.filter(x => (x.S <= s) !== x[key]).length;
      if (err < bestErr) { bestErr = err; best = s; }
    }
    return r.S <= best;
  });
}

const errors = (rows, pred, key) => rows.reduce((n, r, i) => n + (pred[i] !== r[key] ? 1 : 0), 0);

const report = {};
for (const [gpu, rows] of Object.entries(ledgers)) {
  const g = report[gpu] = { n: rows.length, eps, kept: {}, policies: {} };
  for (const key of ['keep_anchor', 'keep_fastest']) {
    g.kept[key] = rows.filter(r => r[key]).length;
    const p = g.policies[key] = {};
    const costPred = from => {
      const ch = cHat(rows, from);
      return rows.map((r, i) => (key === 'keep_anchor' ? r.t_B : r.t_U) / (r.t_G * (1 + ch[i])) > 1 + predEps);
    };
    p['cost model, same GPU'] = errors(rows, costPred(rows), key);
    p['cost model, other GPU'] = {};
    for (const other of Object.keys(ledgers)) if (other !== gpu)
      p['cost model, other GPU'][other] = errors(rows, costPred(ledgers[other]), key);
    p['anchor rule'] = errors(rows, rows.map(r => (key === 'keep_anchor' ? r.t_B : r.t_U) / r.t_G > 1 + eps), key);
    p['length threshold'] = errors(rows, lengthThreshold(rows, key), key);
    p['always fuse'] = errors(rows, rows.map(() => true), key);
    p['never fuse'] = errors(rows, rows.map(() => false), key);
    if (p['always fuse'] + p['never fuse'] !== rows.length)
      throw new Error(`${gpu}/${key}: always+never = ${p['always fuse'] + p['never fuse']}, expected ${rows.length}`);
    // Where the overhead cannot decide: headroom below 1 means no fusion, however free, can win.
    const hk = key === 'keep_anchor' ? 'headroom_anchor' : 'headroom_fastest';
    g[`decided_by_headroom_${key}`] = rows.filter(r => r[hk] <= 1 + eps).length;
    g[`decided_by_overhead_${key}`] = rows.filter(r => r[hk] > 1 + eps).length;
    const hard = rows.map((r, i) => [r, i]).filter(([r]) => r[hk] > 1 + eps);
    const ch = cHat(rows, rows);
    g[`cost_model_errors_where_overhead_decides_${key}`] =
      hard.filter(([r, i]) => (((key === 'keep_anchor' ? r.t_B : r.t_U) / (r.t_G * (1 + ch[i]))) > 1 + predEps) !== r[key]).length;
  }
  g.c_median = median(rows.map(r => r.c));
  g.c_range = [Math.min(...rows.map(r => r.c)), Math.max(...rows.map(r => r.c))];
}

for (const [gpu, g] of Object.entries(report)) {
  console.log(`\n# ${gpu}  (n=${g.n}, eps=${eps}, c median ${g.c_median.toFixed(4)}, c range ${g.c_range.map(x => x.toFixed(3)).join(' .. ')})`);
  for (const key of ['keep_anchor', 'keep_fastest']) {
    console.log(`  ${key}: gate keeps ${g.kept[key]}; headroom decides ${g[`decided_by_headroom_${key}`]}, overhead decides ${g[`decided_by_overhead_${key}`]}` +
      ` (cost model wrong in ${g[`cost_model_errors_where_overhead_decides_${key}`]} of those)`);
    for (const [name, v] of Object.entries(g.policies[key]))
      console.log(`     ${name.padEnd(24)} ${typeof v === 'object' ? Object.entries(v).map(([k, n]) => `${k}:${n}`).join('  ') : v}`);
  }
}
if (jsonOut) fs.writeFileSync(jsonOut, JSON.stringify(report, null, 2) + '\n');

if (csvOut) {
  // Per configuration: the measurement, the verdicts, and the cost model's prediction with c_hat
  // taken on this GPU and on each of the other ledgers (the "cost model, other GPU" row).
  const others = Object.keys(ledgers);
  const cols = ['gpu', 'model', 'Hq', 'Hkv', 'D', 'S', 'causal', 'status', 'gate_pass',
    't_G_ms', 't_B_ms', 't_F_ms', 't_norm_only_ms', 't_compiled_ms', 't_vendor_ms', 't_U_ms', 'fastest_unfused',
    'pair_ratio', 'retest_ratio', 'speedup_vs_anchor', 'speedup_vs_fastest_unfused',
    'keep_vs_anchor', 'keep_vs_fastest', 'c', 'c_hat_same_gpu', 't_F_predicted_ms',
    'predicted_keep_vs_anchor', 'predicted_keep_vs_fastest', 'headroom_vs_anchor', 'headroom_vs_fastest'];
  for (const o of others) cols.push(`c_hat_from_${o}`, `t_F_predicted_ms_from_${o}`,
    `predicted_keep_vs_anchor_from_${o}`, `predicted_keep_vs_fastest_from_${o}`);
  const lines = [cols.join(',')];
  for (const [gpu, rows] of Object.entries(ledgers)) {
    const ch = cHat(rows, rows);
    const chFrom = Object.fromEntries(others.map(o => [o, cHat(rows, ledgers[o])]));
    rows.forEach((r, i) => {
      const tHat = r.t_G * (1 + ch[i]);
      const line = [gpu, r.model, r.Hq, r.Hkv, r.D, r.S, r.causal, r.status, r.gate_pass,
        r.t_G, r.t_B, r.t_F, r.t_norm_only, r.t_compiled, r.t_vendor, r.t_U, r.fastest_unfused,
        r.pair_ratio, r.retest_ratio === null ? '' : r.retest_ratio, r.t_B / r.t_F, r.t_U / r.t_F,
        r.keep_anchor, r.keep_fastest, r.c, ch[i], tHat,
        r.t_B / tHat > 1 + predEps, r.t_U / tHat > 1 + predEps, r.headroom_anchor, r.headroom_fastest];
      for (const o of others) {
        if (o === gpu) { line.push('', '', '', ''); continue; }   // the same-GPU columns already hold it
        const t = r.t_G * (1 + chFrom[o][i]);
        line.push(chFrom[o][i], t, r.t_B / t > 1 + predEps, r.t_U / t > 1 + predEps);
      }
      lines.push(line.join(','));
    });
  }
  fs.writeFileSync(csvOut, lines.join('\n') + '\n');
  console.log(`\nwrote ${csvOut} (${lines.length - 1} configurations)`);
}
