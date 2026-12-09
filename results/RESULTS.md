# Result data

The files in this folder hold only the fields needed to check the reported ratios. They contain no weights, raw receipts, profiler traces, hostnames, GPU UUIDs, process IDs or private paths. Values above one mean the fused arm is faster. Ratios hold for the GPU and software stack named in each file and are not compared across them.

The whole-model decode and training results (the deployment matrix of the paper) come from receipts that are not published. Their runners are in [`experiments/whole_model/`](../experiments/whole_model/README.md).

## Normalization census and cost model

`normalization_census/{a100,a800,h100,h200}.json` holds one ledger per GPU. The census folds Q/K RMSNorm into a Triton attention kernel. It covers nine Qwen3 and Gemma-3 models at batch 1, sequence lengths 128 to 2,048, with and without causal masking: 144 configurations per GPU.

Each row gives the measured median of every arm:

- `t_G`: the anchor alone
- `t_B`: the anchor after a separate normalization
- `t_F`: the fused kernel
- `t_compiled`: `torch.compile`
- `t_vendor`: SDPA

Each row also has the paired ratio, its retest and the correctness checks. `experiments/whole_model/analysis/census_ledger.js` builds the ledgers from receipts of `src/e1_qk_publication_v3.py`. Qwen3-1.7B uses the released geometry (16 query heads, 8 KV heads, D=128).

```bash
node experiments/whole_model/analysis/planner_predict.js results/normalization_census/{a100,a800,h100,h200}.json
```

The script predicts each gate verdict from the ledgers without timing the fused kernel. It prints the wrong-prediction counts of the cost model and of the reference policies (anchor rule, length threshold, always fuse, never fuse), for priors from the same GPU and from other GPUs.

Results:

- **Census counts.** The fused kernel beats the same anchor in 77 configurations on H100 and 69 on H200. It beats the fastest unfused implementation in 33 and 32.
- **Cost-model accuracy.** With priors from the same GPU, the cost model is right in 560 of 576 verdicts against the fastest unfused implementation.
- **Paper table.** The script reproduces every cell of the paper's table except one. For A800 against the fastest unfused implementation with priors from H100, it gives 6 errors where the table prints 7.

`e1_qk_speedups.csv` is an earlier batch-1 run of the same census on H100 and H200. It is kept only because the `--refine` mode of `src/e1_rope_publication_v1.py` reads its shape list. Use the ledgers for numbers.

## Noise floor

- `e7_aa_noise_floor.csv`: seven paired A/A rows per device on H100 and H200, including short sequences and prefill-shaped controls.
- `e7_rope_aa_h100_h200.csv`: six A/A rows per device for the RoPE attention runner.

Timing an unfused implementation against itself gives ratios within 0.990–1.004 on H100 and H200. This sets the noise floor ε = 0.004 on these GPUs.

## Residual epilogue

`e4_residual_speedups.csv` has 32 model-shaped configurations per GPU. Each has the plain Triton GEMM with a separate addition, the fused epilogue, and an explicit `torch.addmm` comparator.

- **Against its own anchor.** The fused kernel beats it in 29 of 32 configurations on H100 and all 32 on H200, by up to 1.13× and 1.10×.
- **Against cuBLAS.** cuBLAS adds the residual inside its own GEMM call. It stays ahead in all configurations on H100 and in 30 of 32 on H200.

## Rejected fusion sites

- `e8_failure_cases.csv`: H200 rows for RMSNorm in the projection prologue (Qwen3-0.6B) and SwiGLU in the projection epilogue (Llama3-8B, Qwen2.5-3B). Each row gives plain, fused and vendor timings. The SwiGLU epilogue beats its anchor by 1.02–1.06× and still loses to cuBLAS.
- `e3a_h200_speedups.csv` (H200) and `20261017/e3a_h100_strict/` (H100): staged normalization in MoE expert GEMMs over 36 configurations per GPU. Forward plus backward, the in-loop and staged candidates are slower than the unfused expert path in every configuration of these two files. `20261017/e3a_h200_strict_*.csv` is a strict H200 rerun of the same grid with trace and exclusivity checks.
- `20261017/c_h100_gpu3_strict/` (H100) and `abc/c_strict_20261017/` (H200): jagged concatenation with LayerNorm on a public recommendation workload, 64 configurations. On H100 the fused kernel beats `torch.compile` in all 64 and loses to a single PyTorch LayerNorm kernel in 61.

These are isolated operator studies and do not imply end-to-end acceleration.
