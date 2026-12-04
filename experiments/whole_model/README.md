# Whole-model and optimized-kernel experiments

Runners and analysis scripts of the open-model campaign (A100, A800, H100 and H200, November 2026). `EXPERIMENT_DESIGN.md` gives the design: factor levels and verdict rules. Every runner writes a JSON receipt with its protocol, source hashes, correctness numbers, all timing arms and the verdict. Receipts are not published because they carry host identifiers.

## Runners

| File | What it measures |
|---|---|
| `e2e_decode2.py` (with `e2e_decode.py`, `decode_mlp.py`) | One decode step of a whole model (model types llama, qwen2, qwen3, mistral and gemma) with fused kernels per layer, against eager PyTorch, `torch.compile` in its default and max-autotune modes, and the same kernels without fusion. `--data FILE` takes the prompts from a text file; `--cpu-check` compares the functional step with transformers. |
| `e2e_decode_hybrid.py` | Whole-model decode for the Qwen3.5 and Qwen3.8 hybrid decoders: the token mixers come from transformers in every arm, only the MLP block is fused. |
| `train_step_ce.py` (with `lmhead_kernels.py`) | A whole-model training step in which the loss and its backward pass run as one fused kernel. One-step gradient check against an FP32 oracle, loss trajectories, held-out perplexity, paired step timing against eager and compiled references, retest, self-comparison. Optimizers: AdamW, SGD, Muon. `--gpus N` spreads the layers over several GPUs. |
| `train_step_ce_pp.py` | The same training step as a two-node pipeline over gloo send/recv of the hidden state, for models that do not fit on one node. |
| `lmhead_bench.py` | The LM head with its loss and backward pass in isolation, over the (hidden, vocabulary) shapes of released models. |
| `recensus_driver.py` (with `e1_rope_refined_census.py`, `e1_rope_refined_impl.py`, `e1_qk_publication_v3_refined.py`) | Q/K normalization, with or without RoPE, fused into attention, using the kernel after the optimization steps. Baselines: the same attention kernel after separate kernels, `torch.compile`, eager SDPA. |
| `e2e_prefill.py` | Whole-model prefill with the fused attention kernel, every arm a CUDA-graph replay. |
| `agent_ablation_suite.py` | Matched controller ablation on one decode shape: model-only, harness-only and full-controller arms under the same harness, gate and timing budget. |
| `queue_v3.sh` | Stage queue with one worker per GPU. A stage starts only on an idle GPU and stops if another process appears on it. |
| `tests/check_decode_functional.py` | CPU check that the PyTorch code of the decode harness agrees with transformers on small random checkpoints. |

`slim.py` drops the raw sample arrays from a receipt; `summarize.js` prints one block per receipt.

## Running

Requirements: Linux, an NVIDIA GPU, PyTorch with Triton, `transformers` and `safetensors`, and local copies of the checkpoints (`<models>/<name>/config.json` and weights).

```bash
python e2e_decode2.py --model-dir $MODELS/Qwen3-0.6B --autotune --data wikitext2_train.txt --output out/dec.json
python train_step_ce.py --model-dir $MODELS/Qwen3-0.6B --shapes 8x512 --steps 100 --warmup 10 --data wikitext2_train.txt --retest --aa --compile --lean --output out/train.json
python recensus_driver.py --mode rope --models Qwen3-8B --sizes 128,256,384,512 --batches 1,8,32 --causal-modes false,true --bn 128 --output out/census.json
```

Each script documents its flags in its header and under `--help`.

## Analysis

| Script | Output |
|---|---|
| `analysis/build_public_data.js` | `data.js` of the project page and per-experiment CSV tables from the receipts: `node analysis/build_public_data.js <results_a800> <results_h200> <results_h100> <out dir> [<results_a100>]` |
| `analysis/gen_results_md.js` | A markdown summary from `data.js`: `node analysis/gen_results_md.js <data.js> <out.md>` |
| `analysis/campaign.js` | The stage plan of the whole matrix and a status report over a directory of receipts. |
| `analysis/train3_numbers.js`, `analysis/recensus_numbers.js`, `analysis/longseq_diag.js` | Per-row printouts of the training and census receipts, and the split of the long-sequence result into what the fusion adds over its own anchor and how that anchor compares with the PyTorch attention paths. |

## Scope

The decode and loss kernels in this folder were written with a coding agent directed by an author; they are measurements of fused kernels under the gates, not outputs of a fully automatic synthesis pipeline. Inputs are WikiText-2 text or seeded token ids, as recorded in each row. Results hold for the GPU and software stack named in the row.
