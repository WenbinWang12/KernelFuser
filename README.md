<div align='center'>

<img src='docs/assets/img/banner.svg' alt='KernelFuser: automating kernel fusion with LLM agents' width='100%'>

<p><b>LLM agents write the fused kernels. Fixed gates decide where they run.</b></p>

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

Kernel fusion merges memory-bound operators into neighboring GEMM and attention kernels so that intermediate tensors stay on chip. These fused kernels are still written by hand for each model and GPU. LLM agents can now write GPU kernels, but two risks remain: a kernel with correct outputs can still change the parameter updates in training, and a correct kernel can lose to the fastest unfused implementation.

KernelFuser plans fusions on the forward and backward graphs of a PyTorch module and lets LLM agents write the fused kernels. Fixed gates admit a kernel only at the shapes where it preserves every parameter update and beats the fastest unfused implementation. Before any kernel is written, a cost model predicts whether a fusion pays off.

- **Gated, not trusted.** The agents edit only kernel sources. Tests, tolerances, timing harness and gates are fixed before synthesis and checked for tampering afterwards.
- **Per-shape verdicts.** A kernel is kept at a shape only if it beats the fastest unfused implementation by more than the noise floor ε. Every other shape runs the original operators.
- **Predicted before written.** The cost model estimates the fused time from the fusion overhead recorded on other architectures and ranks plans by the time they can save.
- **Honest accounting.** A rejected or invalid configuration counts as 1.000× in every deployed geometric mean.

## How it works

<p align='center'><img src='docs/assets/img/overview.png' alt='KernelFuser pipeline: Model Parser, Fusion Explorer with cost model, Kernel Synthesizer, Kernel Assembler' width='100%'></p>

| Component | What it does |
|---|---|
| **Model Parser** | Captures the forward graph with TorchDynamo and the backward graph with AOTAutograd, profiles every unfused kernel, and gives the saved fraction `f` of each candidate. |
| **Fusion Explorer** | Enumerates legal plans around each GEMM and attention anchor, largest first, and backs off to sub-chains when a plan fails. |
| **Cost model** | With fusion overhead `c = t_F / t_G - 1`, a fusion beats its baseline iff `f > c / (1 + c)`. It predicts `t_F` as `t_G (1 + ĉ)` from the median overhead `ĉ` of the same fusion type on other architectures. |
| **Kernel Synthesizer** | A generator agent writes and tunes forward and backward kernels from verified templates. A supervisor agent runs fixed tests and returns each failure. |
| **Kernel Assembler** | A correctness gate checks outputs, gradients, the loss and every parameter update. A performance gate then times the kernel against compiled PyTorch, the vendor library and the unfused anchor. Kept kernels are installed behind shape and dtype checks. |

Every verdict goes to an append-only **evidence ledger**, which the cost model reads for later models. Kept kernels go to a **Kernel Repository** for reuse.

## Results

| | Setting | Outcome |
|---|---|---|
| **Production** | Industrial ranking model, B200 | 8 kernels (3 Triton, 1 Helion, 4 TLX), all 8 pass the correctness gate. The 5 in production training raise training QPS by more than 10% over eager PyTorch. |
| **Decode steps** | 18 open-weight LLMs on A100, A800, H100 and H200 | The fused step is kept in 229 of 360 configurations. The deployed speedup of a model reaches 1.27× on A100, 1.40× on A800 and 1.37× on H100 and H200. |
| **Training steps** | Same models, fused LM-head loss and backward | AdamW: 11 of 72 steps kept, at 1.011–1.031×. Muon: 2 of 72. |
| **Attention census** | Q/K normalization and RoPE fused into attention, nine Qwen3 and Gemma-3 models | Kept in 142 of 216 configurations on H200 and 80 of 216 on A800. |
| **Cost model** | Normalization census, 144 configurations per GPU, four GPUs | Predicts the gate verdict against the fastest unfused implementation in 560 of 576 configurations. |
| **Correctness gate** | SwiGLU kernels in 13 checkpoints. Full training steps of two MoE models on H200. | All 13 pass. Parameter updates are equal for OLMoE-1B-7B and within 1.6×10⁻⁵ for Qwen3-30B-A3B. |

<p align='center'><img src='docs/assets/img/evidence_levels.png' alt='The same fusions measured as kernels, in one MLP block and in whole steps on A800' width='92%'></p>

The figure shows the same fusions measured as kernels, in one MLP block, and in whole steps on A800 for Qwen3-0.6B and Qwen3-8B. Each tick is one shape at its speedup over the fastest unfused implementation. A dark tick is kept and a light tick is rejected. A fusion pays in a whole step only when the fused operators take a large share of the step. That holds in decode, where every GEMM is small, and rarely in prefill or training.

The per-model deployment matrix, the census, the controlled sweeps, the six rejected fusion sites and the cost-model table are on the [project page](https://wenbinwang12.github.io/KernelFuser/).

## Fusion types

The agents work on four kinds of fusion site. The green box is the fused kernel, and the red dashed paths are the HBM round trips it removes.

| Memory-bound chain | Prologue | Epilogue | Multi-GEMM chain |
|:---:|:---:|:---:|:---:|
| <img src='docs/assets/img/types_membound.png' width='230' alt='chain of memory-bound operators fused into one kernel'> | <img src='docs/assets/img/types_prologue.png' width='230' alt='memory-bound operator fused into the GEMM input'> | <img src='docs/assets/img/types_epilogue.png' width='230' alt='memory-bound operator fused into the GEMM output'> | <img src='docs/assets/img/types_multigemm.png' width='230' alt='two GEMMs fused with the intermediate kept on chip'> |
| Concat-LayerNorm | RMSNorm-GEMM | GEMM-LayerNorm, GEMM-RMSNorm | Two-GEMM Chain, GEMM-Transpose-GEMM |

Not every site pays. The gates fall back to the unfused path at six further sites:

- normalization in the projection prologue
- SwiGLU in the projection epilogue
- final normalization in the LM head
- the loss in the LM-head epilogue
- staged normalization in MoE expert GEMMs
- jagged concatenation with LayerNorm

Where the anchor is a vendor GEMM, cuBLAS keeps the lead even when the fused kernel beats its own Triton anchor.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | Project page, deployed to GitHub Pages by `.github/workflows/pages.yml`. `docs/assets/data.js` is generated from the tables and text of the paper, and every count is checked against them. |
| `experiments/whole_model/` | Whole-model decode (dense, hybrid and MoE), training-step, LM-head and prefill runners, the attention census driver, and analysis scripts including the cost-model replay. See its [README](experiments/whole_model/README.md). |
| `src/` | Kernel-level operator studies and reusable kernels. |
| `results/` | Sanitized CSV summaries of the kernel-level studies and the per-GPU ledgers of the normalization census, indexed in [RESULTS.md](results/RESULTS.md). |
| `data/abc/` | Input manifest of the jagged Concat-LayerNorm study. |
| `tests/` | SwiGLU SM90 test. |

## Kernel-level studies

<details>
<summary><b>Operator studies in <code>src/</code></b> (click to expand)</summary>

<br>

| Files | What they study |
|---|---|
| `e1_qk_publication_v3.py` | Normalization census: Q/K RMSNorm folded into a Triton attention kernel against the same anchor after a separate normalization, `torch.compile` and SDPA. Its ledgers drive the cost-model evaluation. |
| `e1_rope_publication_v1.py` | Q/K RMSNorm and RoPE fused into attention, with FP32 oracle checks, paired compiled and vendor arms, fresh retests and Chrome traces. |
| `e2_qwen3_rope_prefill.py` | Qwen3-8B prefill runner. No timing row is emitted when the baseline agreement gate fails. |
| `e3a_moe_publication.py`, `e3a_moe_strict.py`, `moe_staged_strict.py`, `norm_into_gemm_kernel.py` | Staged normalization in MoE expert GEMMs, and its strict receipt runner. |
| `c_jagged_recsys.py`, `c_dlrm_concat_ln.py` | Jagged concatenation with LayerNorm on a public recommendation workload. |
| `e4_model_shapes_publication_v2.py`, `e4_epilogue_publication.py`, `epilogue_sites.py` | Residual epilogue against an explicit `torch.addmm` comparator. |
| `e7_rope_aa.py`, `e7_aa_noise_floor_v3.py` | A/A controls that set the noise floor. |
| `e8_forward_publication.py` | Normalization and SwiGLU into projection GEMMs against cuBLAS. |
| `fusion_harness.py` | Shared randomized device timing and compiler-evidence utilities. |
| `swiglu/`, `tlx_pilot/`, `tlx_ads_sm90_port/` | Reusable pointwise and TLX kernels used by the studies above. The SM90 fallback carries its Apache-2.0 notice. |

</details>

## Reproduction

The runners need Linux, CUDA, PyTorch, Triton and a supported NVIDIA GPU. TLX kernels need a TLX-enabled Triton build. Ratios are interpreted within each device and software stack, never across them.

```bash
mkdir -p outputs
python src/e1_qk_publication_v3.py --output outputs/e1-census.json
python src/e1_rope_publication_v1.py --output outputs/e1-rope.json --trace-dir outputs/e1-rope-traces
python src/e7_aa_noise_floor_v3.py --out outputs/e7-aa.json --trace-dir outputs/e7-aa-traces

# Cost-model table from the published census ledgers (no GPU needed)
node experiments/whole_model/analysis/planner_predict.js results/normalization_census/{a100,a800,h100,h200}.json
```

The whole-model runners (decode, training step, LM head, prefill) are listed with their arguments in [experiments/whole_model/README.md](experiments/whole_model/README.md).

Generated receipts and traces can contain host identifiers and local paths. They are git-ignored and must be sanitized before sharing. A passing correctness check alone is not a speedup claim: the timing, retest and exclusivity gates must also pass.

## Claim boundaries

> [!IMPORTANT]
> - The production result is measured on one proprietary ranking model. Its shapes, timings and kernels are not part of this repository.
> - The kernel-level runners in `src/` are isolated operator studies. They do not establish whole-model gains.
> - The decode and loss kernels in `experiments/whole_model/` were written with a coding agent directed by an author. They are measurements of fused kernels under the gates, not outputs of a fully automatic run of the pipeline.
> - Raw whole-model receipts are not published because they carry host identifiers. The numbers on the project page are taken from the paper's tables and text.

The repository intentionally excludes manuscript working files, model weights, raw receipts, profiler traces, credentials, session transcripts and private paths.

## License

First-party code is MIT unless a directory states otherwise. The SM90 fallback in `src/tlx_ads_sm90_port/` carries its Apache-2.0 attribution notice. PyTorch, Triton, `fbtriton`, CUDA and NVIDIA tooling remain separate dependencies.
