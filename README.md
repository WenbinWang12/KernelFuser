<div align='center'>

<img src='docs/assets/img/banner.svg' alt='KernelFuser: automating kernel fusion with LLM agents' width='100%'>

<p><b>LLM agents write the fused kernels. The measurements decide which ones ship.</b></p>

<p>
<a href='https://wenbinwang12.github.io/KernelFuser/'><b>Project page</b></a> &nbsp;·&nbsp;
<a href='docs/assets/overview.mp4'>Overview video</a> &nbsp;·&nbsp;
<a href='#results'>Results</a> &nbsp;·&nbsp;
<a href='experiments/whole_model/README.md'>Experiments</a> &nbsp;·&nbsp;
<a href='results/RESULTS.md'>Data</a>
</p>

<p>
<img src='https://img.shields.io/badge/license-MIT-2f9e55' alt='MIT license'>
<img src='https://img.shields.io/badge/kernels-Triton%20%7C%20TLX%20%7C%20Helion-4a76a8' alt='Triton, TLX and Helion kernels'>
<img src='https://img.shields.io/badge/GPUs-A100%20%7C%20A800%20%7C%20H100%20%7C%20H200-f0a030' alt='A100, A800, H100 and H200'>
<img src='https://img.shields.io/badge/production-B200-7a5cc2' alt='Production run on B200'>
</p>

</div>

## About

In a PyTorch module every operator is its own kernel, and every kernel boundary is a round trip through HBM. Fusing operators removes those trips, but a correct fused kernel is not always a faster one: against cuBLAS or a compiled baseline it can lose.

KernelFuser therefore treats fusion as an **admission problem**. Agents propose and tune fused kernels. A correctness gate and a performance gate against the fastest unfused implementation then decide, for each input shape, whether a kernel is deployed. Everything else falls back to the original kernels.

- **Gated, not trusted.** A kernel ships only if it passes both gates, and the keep threshold is 1.01×.
- **Cost-model guided.** The explorer ranks candidate plans and backs off to sub-chains when a plan is rejected.
- **Three scales of evidence.** Kernel, module and end-to-end results are reported side by side.
- **Honest accounting.** A rejected or invalid shape counts as 1.000× in every deployed geometric mean.

## How it works

<p align='center'><img src='docs/assets/img/overview.png' alt='KernelFuser pipeline: Model Parser, Fusion Explorer, Kernel Synthesizer, Kernel Assembler' width='100%'></p>

| Stage | What it does |
|---|---|
| **1 · Model Parser** | Extracts forward and backward graphs and profiles each operator. |
| **2 · Fusion Explorer** | Ranks plans with the cost model; a plan is worth building when `f > c / (1 + c)`. |
| **3 · Kernel Synthesizer** | A generator and a supervisor agent write, test and tune forward and backward kernels. |
| **4 · Kernel Assembler** | Checks correctness, including weight updates, then performance against the best unfused path, and admits kernels per shape behind a guarded dispatch. |

Two stores close the loop: an **evidence ledger** that records the verdict of every attempt and feeds priors back to the explorer, and a **kernel repository** of verified kernels for reuse.

## Results

<p align='center'><img src='docs/assets/img/evidence_levels.png' alt='Speedup over the fastest unfused implementation, one marker per measured shape, at kernel, module and end-to-end level' width='92%'></p>

Each marker is one measured shape on Qwen3-0.6B or Qwen3-8B. Filled markers were kept by the gate, hollow markers were rejected, and the dotted line is the 1.01× keep threshold.

| | Setting | Outcome |
|---|---|---|
| **Production** | Ranking-model training on B200 | 8 kernels generated, 8 correct, 5 deployed: more than 1.10× training QPS over eager PyTorch |
| **Planning** | Cost model, same GPU | 285 of 288 fuse-or-skip decisions agree with the best unfused implementation |
| **Agent control** | Qwen3-0.6B decode, B=1, T=1024, A800 | model only 0.7367× (rejected), harness only 0.7333× (rejected), full controller 1.1435× (kept after 73 proposals) |
| **Open-weight LLMs** | A100, A800, H100, H200: decode, AdamW and Muon steps | decode kept on 14 of 16 models; Muon training steps keep nothing (0 of 17 rows) |

Full tables, per-GPU numbers and the six rejected fusion sites are on the [project page](https://wenbinwang12.github.io/KernelFuser/).

## Fusion types

The agents work on four kinds of fusion site. The green box is the fused kernel, and the red dashed paths are the HBM round trips it removes.

| Memory-bound chain | Prologue | Epilogue | Multi-GEMM chain |
|:---:|:---:|:---:|:---:|
| <img src='docs/assets/img/types_membound.png' width='230' alt='chain of memory-bound operators fused into one kernel'> | <img src='docs/assets/img/types_prologue.png' width='230' alt='memory-bound operator fused into the GEMM input'> | <img src='docs/assets/img/types_epilogue.png' width='230' alt='memory-bound operator fused into the GEMM output'> | <img src='docs/assets/img/types_multigemm.png' width='230' alt='two GEMMs fused with the intermediate kept on chip'> |
| Concat-LayerNorm | RMSNorm-GEMM | GEMM-LayerNorm, GEMM-RMSNorm | Two-GEMM Chain, GEMM-Transpose-GEMM |

Not every site pays. The gates reject, for example, RMSNorm into a dense projection GEMM (cuBLAS headroom) and staged normalization into MoE expert GEMMs (the normalization is repeated in each expert). Those shapes stay on the original kernels.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | Project page, deployed to GitHub Pages by `.github/workflows/pages.yml`. `docs/assets/data.js` holds every number shown on the page. |
| `experiments/whole_model/` | Whole-model decode, training-step, LM-head and prefill runners, the optimized attention census and the analysis scripts. See its [README](experiments/whole_model/README.md). |
| `src/` | Kernel-level operator studies and reusable kernels. |
| `results/` | Sanitized CSV summaries of the kernel-level studies, indexed in [RESULTS.md](results/RESULTS.md). |
| `data/abc/` | Input manifest of the jagged Concat-LayerNorm study. |
| `tests/` | SwiGLU SM90 test. |

## Kernel-level studies

<details>
<summary><b>Operator studies in <code>src/</code></b> (click to expand)</summary>

<br>

| Files | What they study |
|---|---|
| `e1_qk_publication_v3.py` | Legacy B=1, no-RoPE Q/K RMSNorm census. |
| `e1_rope_publication_v1.py` | RoPE-aware Q/K RMSNorm+RoPE isolated runner with FP32 oracle checks, paired compiled/vendor arms, fresh retests, GPU snapshots and compressed Chrome traces. |
| `e1_rope_refined_impl.py`, `e1_rope_refined_census.py` | The K-once, query-fused RoPE path and its paired isolated census. `e2e_prefill_refined.py` uses the same kernel in a Qwen3 prefill runner. |
| `e2_qwen3_rope_prefill.py` | Qwen3-8B prefill runner. No timing row is emitted when the baseline agreement gate fails. |
| `e3a_moe_publication.py`, `e3a_moe_strict.py`, `moe_staged_strict.py`, `norm_into_gemm_kernel.py` | Expert-local MoE studies and the strict receipt runner. |
| `c_jagged_recsys.py`, `c_dlrm_concat_ln.py` | Jagged concatenation plus segment LayerNorm on a recommendation-style workload. |
| `e4_model_shapes_publication_v2.py`, `e4_epilogue_publication.py`, `epilogue_sites.py` | Residual epilogue against an explicit `torch.addmm` comparator. |
| `e7_rope_aa.py`, `e7_aa_noise_floor_v3.py` | A/A noise-floor controls. |
| `e8_forward_publication.py` | Pointwise and norm-into-GEMM comparisons, including the B200 ADS snapshot runs. |
| `fusion_harness.py` | Shared randomized device timing and compiler-evidence utilities. |
| `swiglu/`, `tlx_pilot/`, `tlx_ads_sm90_port/` | Reusable pointwise and TLX experiments with their own scope notes. The ADS-derived SM90 fallback carries its Apache-2.0 notice. |

</details>

## Reproduction

The runners need Linux, CUDA, PyTorch, Triton and a supported NVIDIA GPU. TLX kernels need a TLX-enabled Triton build. Ratios are interpreted within each device and software stack, never across them.

```bash
mkdir -p outputs
python src/e1_rope_publication_v1.py --output outputs/e1-rope.json --trace-dir outputs/e1-rope-traces
python src/e1_qk_publication_v3.py --output outputs/e1-legacy.json
python src/e7_aa_noise_floor_v3.py --out outputs/e7-aa.json --trace-dir outputs/e7-aa-traces
```

The whole-model runners (decode, training step, LM head, prefill) are listed with their arguments in [experiments/whole_model/README.md](experiments/whole_model/README.md).

Generated receipts and traces can contain host identifiers and local paths. They are git-ignored and must be sanitized before sharing. A passing correctness check alone is not a speedup claim: the timing, retest, trace and exclusivity gates must also pass.

## Claim boundaries

> [!IMPORTANT]
> - The kernel-level runners are isolated, forward-only operator studies. They do not establish whole-model gains.
> - E3a is expert-local and has no routing or parameter update.
> - E4 is a diagnostic against the vendor gate.
> - The B200 ADS CSVs in `results/` are snapshot diagnostics (`ads_matches_pinned_public=False`, `publication_eligible=False`). The ADS source is not copied into this repository.
> - Whole-model numbers on the project page come from receipts that carry host identifiers and are therefore not published. `docs/assets/data.js` is generated from them by `experiments/whole_model/analysis/build_public_data.js`.

The repository intentionally excludes manuscript working files, model weights, raw receipts, profiler traces, credentials, session transcripts and private paths.

## License

First-party code is MIT unless a directory states otherwise. The ADS-derived SM90 fallback carries its Apache-2.0 attribution notice. PyTorch, Triton, `fbtriton`, CUDA and NVIDIA tooling remain separate dependencies.
