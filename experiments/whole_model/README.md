# Whole-model and optimized-kernel experiments

These are the runners and analysis scripts of the open-weight LLM experiments: 18 models on A100, A800, H100 and H200. Every runner writes a JSON receipt with its protocol, source hashes, correctness numbers, all timing arms and the verdict. Receipts are not published because they carry host identifiers.

## Verdict rules

- **Baseline.** The fastest of `torch.compile` (default mode), eager PyTorch with cuBLAS or SDPA, and the same anchor after separate kernels. For decode steps it also includes `torch.compile` in `max-autotune` mode.
- **Correctness first.** Every fused arm is compared with an FP32 reference before it is timed. For a whole model, the relative ℓ2 error may be at most 1.5 times the larger error of eager PyTorch and the compiled model, and never more than 0.05. Training steps also compare the loss and the update of every parameter.
- **Timing.** All arms run inside CUDA graphs with exclusive use of the GPU, in interleaved rounds after warm-up, in random order per sample.
- **Retest.** A configuration with a speedup above 1.01 is measured again with fresh captures and a different seed.
- **Keep rule.** A configuration is kept only if its speedup over the baseline exceeds 1 + ε. The noise floor ε comes from A/A timing: 0.004 on H100 and H200, 0.01 on A800.
- **Deployed speedup.** A rejected or invalid configuration counts as 1.000×, because it runs the original code.

## Runners

| File | What it measures |
|---|---|
| `e2e_decode2.py` (with `e2e_decode.py`, `decode_mlp.py`) | One decode step of a whole model (model types llama, qwen2, qwen3, mistral and gemma). The candidate fuses each decoder layer into five kernels; its two RMSNorm prologues are fused or left separate per shape. It is timed against eager PyTorch, both `torch.compile` modes and the same kernels without fusion. `--data FILE` takes the prompts from a text file. `--cpu-check` compares the functional step with transformers. |
| `e2e_decode_hybrid.py` | Whole-model decode for the Qwen3.5 and Qwen3.8 hybrid decoders. The token mixers come from transformers in every arm; only the MLP block is fused. |
| `e2e_decode_moe.py` (with `moe_route.py`) | Whole-model decode for the MoE checkpoints Qwen3-30B-A3B and Qwen3.5-35B-A3B. The fused gate/up and down kernels run per routed expert. `moe_route.py` resolves the expert set of a fixed input before capture, so the per-expert loop runs with static shapes inside a CUDA graph. The receipt records both the transformers baseline and the routing-resolved one. |
| `train_step_ce.py` (with `lmhead_kernels.py`) | A whole-model training step in which the loss and its backward pass run as one fused kernel. It covers a one-step gradient check against an FP32 oracle, loss trajectories, held-out perplexity, and paired step timing against eager and compiled references with retest and self-comparison. `--optimizer adamw\|sgd\|muon`. Muon applies to the two-dimensional hidden parameters and AdamW to the rest. `--gpus N` spreads the layers over several GPUs, and `--layers-per-gpu a,b,...` sets the split. |
| `train_step_ce_pp.py` | The same training step as a two-node pipeline over gloo send/recv of the hidden state, for models that do not fit on one node. |
| `lmhead_bench.py` | The LM head with its loss and backward pass in isolation, over the (hidden, vocabulary) shapes of released models. |
| `recensus_driver.py` (with `e1_rope_refined_census.py`, `e1_rope_refined_impl.py`, `e1_qk_publication_v3_refined.py`) | The attention census: Q/K normalization, with or without RoPE, fused into attention, using the kernel after the optimization steps. Baselines are the same attention kernel after separate kernels, `torch.compile` and eager SDPA. |
| `e2e_prefill.py` | Whole-model prefill with the fused attention kernel, every arm a CUDA-graph replay. |

`slim.py` drops the raw sample arrays from a receipt. `summarize.js` prints one block per receipt.

## Tests

The tests need no GPU and no checkpoint. Run them from this folder:

| File | What it checks |
|---|---|
| `tests/check_decode_functional.py` | The PyTorch code of the decode harness agrees with transformers on small random checkpoints. |
| `tests/test_moe_route.py` | The routing-resolved MoE block equals the transformers block. |
| `tests/test_decode_moe_cpu.py` | Everything in `e2e_decode_moe.py` around the two Triton kernels, which are replaced by their PyTorch definitions. This covers the cached step, routing resolution, expert order and accumulation, and the shared expert. |

## Running

Requirements: Linux, an NVIDIA GPU, PyTorch with Triton, `transformers` and `safetensors`, and local copies of the checkpoints (`<models>/<name>/config.json` and weights). The MoE decode runner uses transformers 5.x, whose grouped expert GEMMs can be captured in a CUDA graph.

```bash
python e2e_decode2.py --model-dir $MODELS/Qwen3-0.6B --autotune --data wikitext2_train.txt --output out/dec.json
python e2e_decode_moe.py --model-dir $MODELS/Qwen3-30B-A3B --data wikitext2_train.txt --output out/dec_moe.json
python train_step_ce.py --model-dir $MODELS/Qwen3-0.6B --shapes 8x512 --steps 100 --warmup 10 --data wikitext2_train.txt --retest --aa --compile --lean --output out/train.json
python recensus_driver.py --mode rope --models Qwen3-8B --sizes 128,256,384,512 --batches 1,8,32 --causal-modes false,true --bn 128 --output out/census.json
```

Each script documents its flags in its header and under `--help`.

## Analysis

| Script | Output |
|---|---|
| `analysis/census_ledger.js` | A compact per-GPU ledger of the normalization census from a receipt of `src/e1_qk_publication_v3.py`. The published ledgers are in `results/normalization_census/`. |
| `analysis/planner_predict.js` | The cost-model table: wrong verdict predictions of the cost model and the reference policies over the four ledgers. See [RESULTS.md](../../results/RESULTS.md). |
| `analysis/train3_numbers.js`, `analysis/recensus_numbers.js` | Per-row printouts of the training and census receipts. |
| `analysis/longseq_diag.js` | Splits the long-sequence attention result into what the fusion adds over its own anchor and how that anchor compares with the PyTorch attention paths. |

## Scope

The decode and loss kernels in this folder were written with a coding agent directed by an author. They are measurements of fused kernels under the gates, not outputs of a fully automatic synthesis pipeline. Inputs are WikiText-2 text or seeded token ids, as recorded in each row. Results hold for the GPU and software stack named in the row.
