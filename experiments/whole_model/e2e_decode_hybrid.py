#!/usr/bin/env python3
"""Whole-model decode step of the hybrid-attention checkpoints (Qwen3.5 / Qwen3.8 text decoders), written 2026-11-26.

Three of four layers of these decoders mix tokens with a gated delta rule (a recurrent state and a short causal
convolution) and every fourth layer with gated full attention; e2e_decode2.py implements neither.  This script
measures the same unit as e2e_decode2.py, one new token per sequence over the cached state of T tokens, with a
narrower fusion set:

  token mixer   the transformers modules (linear_attn / self_attn), unchanged, in EVERY arm;
  MLP block     n = RMSNorm(h) * (1 + w);  h + (silu(n Wg^T) * (n Wu^T)) Wd^T        (rows = sequences)
    candidate   the two fused kernels of decode_mlp.py: gate/up GEMMs with the activation product as epilogue and,
                per shape, the norm as prologue ("norm_act_res") or as a separate kernel ("act_res"); down GEMM
                with the residual add as epilogue.  Tiles are chosen per shape by CUDA-graph replay time.
    unfused     the same two GEMM kernels with prologue and epilogue off; norm, activation product and add are
                separate torch.compile'd kernels.
    eager       the transformers MLP and norms.
    compiled    torch.compile(default) of the eager step.
  final norm and LM head: transformers, in every arm.

So a kept row here means that fusing the MLP block alone pays in the whole step; the attention-site fusions of
e2e_decode2.py are not applied to these checkpoints.

State.  The cached state comes from one transformers forward over the T prompt tokens (use_cache).  The step reads
it through a small cache object with the methods the modules call; it never grows: the key/value concatenation and
the convolution-state copy happen in every arm as in transformers, the new recurrent state is discarded.  The step is
therefore idempotent and can be replayed as a CUDA graph.  The row records the distance between this step and the
transformers step on a copy of the real cache (shim_vs_transformers_step).

Correctness oracle: FP32 arithmetic over the BF16 weights for the full T+1 tokens, one layer in FP32 at a time
(forward hooks), as the "wide" path of e2e_decode2.py.  Gate, timing protocol, keep rule and receipt rows are those
of e2e_decode2.py (D1.gate, P.timed_pair, WIN).
"""
from __future__ import annotations

import argparse, copy, gc, json, os, platform, statistics, sys, time, traceback
from pathlib import Path

import torch
import torch.nn.functional as F
import triton

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import decode_mlp as dm          # noqa: E402
import e2e_decode as D1          # noqa: E402
import e2e_prefill as P          # noqa: E402
import e2e_decode2 as E          # noqa: E402  (text_ids)

WIN = D1.WIN
VARIANTS = {"norm_act_res": True, "act_res": False}      # norm prologue inside the gate/up kernel?


def load(model_dir):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, local_files_only=True)
    text = m.model if hasattr(m.model, "layers") else m.model.language_model
    m.to("cuda").eval()
    return m, text


class StepCache:
    """What the modules need from a cache during one cached single-token step; nothing is appended or stored."""
    def __init__(self, conv, rec, keys, values, T):
        self.conv, self.rec, self.keys, self.values, self.T = conv, rec, keys, values, T

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv[layer_idx].clone()          # the module shifts it in place

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.rec[layer_idx]

    def is_recording_past(self, layer_idx):
        return False

    def update_recurrent_state(self, state, layer_idx, **kw):
        return state

    def update(self, key_states, value_states, layer_idx, *a, **kw):
        return torch.cat((self.keys[layer_idx], key_states), dim=2), torch.cat((self.values[layer_idx], value_states), dim=2)

    def get_seq_length(self, *a, **kw):
        return self.T


def prefill_state(text, ids, T):
    out = text(input_ids=ids[:, :T], use_cache=True)
    pkv = out.past_key_values
    conv, rec, keys, values = {}, {}, {}, {}
    for i, layer in enumerate(text.layers):
        if layer.block_type == "linear_attention":
            conv[i] = pkv.get_conv_state(i, state_idx=0).clone()
            rec[i] = pkv.get_recurrent_state(i, state_idx=0).clone()
        else:
            keys[i], values[i] = pkv.layers[i].keys.contiguous(), pkv.layers[i].values.contiguous()
    return StepCache(conv, rec, keys, values, T), pkv


def oracle_logits(m, text, ids, dev="cuda:0"):
    """FP32 arithmetic, BF16-valued weights: each decoder layer is cast to FP32 only while it runs.
    dev: the GPU on which the FP32 layer runs.  With --oracle-device cuda:1 the layer is moved to a second GPU for
    its FP32 pass and back, for checkpoints whose BF16 weights leave no room for an FP32 layer on the first GPU
    (added 2026-11-26 after Qwen3.8-27B ran out of memory in this function on one 80 GB GPU)."""
    def f32(x):
        if torch.is_tensor(x):
            return x.to(dev, torch.float32) if x.is_floating_point() else x.to(dev)
        return x
    def pre(mod, args, kwargs):
        mod.to(dev, torch.float32)
        kw = dict(kwargs)
        for k, v in kw.items():
            kw[k] = tuple(f32(t) for t in v) if isinstance(v, tuple) else f32(v)
        return tuple(f32(a) for a in args), kw
    def post(mod, args, kwargs, out):
        mod.to("cuda:0", torch.bfloat16)
        return out
    hooks = []
    for layer in text.layers:
        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(layer.register_forward_hook(post, with_kwargs=True))
    hooks.append(text.norm.register_forward_pre_hook(lambda mod, args: tuple(a.to("cuda:0") for a in args)))
    try:
        h = text(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
    finally:
        for hk in hooks:
            hk.remove()
        for layer in text.layers:
            layer.to("cuda:0", torch.bfloat16)
    if h.dtype != torch.float32:
        raise RuntimeError(f"oracle hidden state is {h.dtype}, expected float32")
    return F.linear(h, m.lm_head.weight.float())


class Blocks:
    """MLP-block weights in the layout of the Triton kernels (same values as the checkpoint)."""
    def __init__(self, text):
        self.eps = float(text.config.rms_norm_eps)
        # Only the small FP32 gains are kept here.  The GEMM weights are read from the module at call time: the
        # oracle casts every layer to FP32 and back, which replaces the parameter tensors, and references kept from
        # before would hold a second copy of all MLP weights (this is what exhausted 80 GB for Qwen3.8-27B).
        self.layers = text.layers
        self.G = [(1.0 + layer.post_attention_layernorm.weight.detach().float()).contiguous() for layer in text.layers]
        eps = self.eps
        comp = lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, mode="default")
        self.norm = comp(lambda x, g: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * g).to(x.dtype))
        self.act = comp(lambda a, b: F.silu(a) * b)
        self.add = comp(lambda a, b: a + b)

    def W(self, i):
        mlp = self.layers[i].mlp
        return self.G[i], mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach(), mlp.down_proj.weight.detach()

    def candidate(self, i, x, cfg, norm_in):
        g, wg, wu, wd = self.W(i)
        a, _ = dm.gate_up(x if norm_in else self.norm(x, g), g, wg, wu, cfg["gate_up"], True, False, self.eps, norm=norm_in)
        return dm.down(a, wd, x, cfg["down"], True)

    def unfused(self, i, x, cfg):
        g, wg, wu, wd = self.W(i)
        a, b = dm.gate_up(self.norm(x, g), g, wg, wu, cfg["gate_up"], False, False, self.eps)
        return self.add(x, dm.down(self.act(a, b), wd, x, cfg["down"], False))


def make_step(m, text, cache, pos, mlp):
    """mlp(i, layer, h2d) -> h2d including the residual; None = the transformers block."""
    def step(new):
        h = text.embed_tokens(new)[:, None, :]
        for i, layer in enumerate(text.layers):
            x = layer.input_layernorm(h)
            if layer.block_type == "linear_attention":
                x = layer.linear_attn(hidden_states=x, cache_params=cache, attention_mask=None)
            else:
                x, _ = layer.self_attn(hidden_states=x, attention_mask=None, position_ids=None, past_key_values=cache,
                                       position_embeddings=pos)
            h = h + x
            if mlp is None:
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            else:
                h = mlp(i, layer, h[:, 0].contiguous())[:, None, :]
        return m.lm_head(text.norm(h))[:, 0]
    return step


def tune(bl, x0, sub, impl, norm_in, fused):
    """Coordinate search over the tiles of the two GEMM kernels on a chain of the MLP blocks of the first layers."""
    best, log = {"gate_up": dm.DEFAULT, "down": dm.DEFAULT}, {}
    def chain(cfg):
        def run():
            h = x0
            for i in sub:
                h = bl.candidate(i, h, cfg, norm_in) if fused else bl.unfused(i, h, cfg)
            return h
        return run
    for name in ("gate_up", "down"):
        res = {}
        for c in dm.CONFIGS:
            trial = dict(best); trial[name] = c
            try:
                res[c] = dm.graph_time(chain(trial), impl)
            except Exception as exc:
                res[c] = repr(exc)[:160]; torch.cuda.synchronize()
        ok = {c: t for c, t in res.items() if isinstance(t, float)}
        if ok:
            best[name] = min(ok, key=ok.get)
        log[name] = {str(c): t for c, t in res.items()}
    return best, log, dm.graph_time(chain(best), impl, reps=60)


def one_row(m, text, bl, impl, B, T, args, name):
    seed = 6301 + 131 * B + 3 * T
    row = {"model": name, "B": B, "T": T, "seed": seed, "status": "running", "errors": {},
           "gpu_exclusivity": {"before": impl.gpu_snapshot()}}
    monitor = impl.ExclusiveMonitor(); monitor.start()
    try:
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
        t0 = time.time()
        g = torch.Generator(device="cpu").manual_seed(seed)
        if args.data:
            stream, meta = E.text_ids(args.model_dir, args.data)
            starts = torch.randint(0, int(stream.numel()) - (T + 1), (B,), generator=g)
            ids = torch.stack([stream[int(a):int(a) + T + 1] for a in starts]).cuda()
            row["inputs"] = dict(meta, kind="text", window_seed=seed)
        else:
            ids = torch.randint(0, text.config.vocab_size, (B, T + 1), generator=g, dtype=torch.long).cuda()
            row["inputs"] = {"kind": "seeded random token ids"}
        new = ids[:, T].contiguous()
        oracle = oracle_logits(m, text, ids, args.oracle_device)
        cache, pkv = prefill_state(text, ids, T)
        h1 = text.embed_tokens(new)[:, None, :]
        pos_ids = torch.full((3, B, 1), T, device="cuda", dtype=torch.long)
        pos = tuple(t.detach() for t in text.rotary_emb(h1, pos_ids))
        eager = make_step(m, text, cache, pos, None)
        # the shim against the transformers cached step on a copy of the real cache, and idempotence of the step
        z1 = eager(new)
        ref = m.lm_head(text(input_ids=new[:, None], past_key_values=copy.deepcopy(pkv), use_cache=True).last_hidden_state)[:, 0]
        z2 = eager(new)
        row["shim_vs_transformers_step"] = {"relative_l2": float((z1.float() - ref.float()).norm() / ref.float().norm()),
                                            "repeat_max_abs_diff": float((z1.float() - z2.float()).abs().max())}
        del pkv, ref, z1, z2
        if row["shim_vs_transformers_step"]["relative_l2"] > 1e-3 or row["shim_vs_transformers_step"]["repeat_max_abs_diff"] != 0.0:
            raise RuntimeError(f"the step does not reproduce the transformers cached step: {row['shim_vs_transformers_step']}")
        torch.cuda.empty_cache()

        sub = list(range(args.tune_layers))
        x0 = h1[:, 0].contiguous()
        for _ in range(3):
            for i in sub:
                bl.unfused(i, x0, {"gate_up": dm.DEFAULT, "down": dm.DEFAULT})
        torch.cuda.synchronize()
        cands = {v: tune(bl, x0, sub, impl, norm_in, True) for v, norm_in in VARIANTS.items()}
        best = min(cands, key=lambda v: cands[v][2])
        cfg_c, cfg_u, log_u, _ = cands[best][0], *tune(bl, x0, sub, impl, False, False)
        row["variants_ms"], row["variant"] = {v: c[2] for v, c in cands.items()}, best
        row["config"] = {"variant": best, "candidate": {k: list(v) for k, v in cfg_c.items()}, "unfused": {k: list(v) for k, v in cfg_u.items()}}
        row["tuning"] = {"candidate": {v: c[1] for v, c in cands.items()}, "unfused": log_u}
        row["tune_seconds"] = round(time.time() - t0, 1)

        arms = {"eager": lambda: eager(new)}
        comp = torch.compile(eager, dynamic=False, mode="default")
        arms["compiled"] = lambda: comp(new)
        unf = make_step(m, text, cache, pos, lambda i, layer, x: bl.unfused(i, x, cfg_u))
        cand = make_step(m, text, cache, pos, lambda i, layer, x: bl.candidate(i, x, cfg_c, VARIANTS[best]))
        arms["unfused"] = lambda: unf(new)
        arms["candidate"] = lambda: cand(new)
        row["correctness"], row["build_seconds"] = {}, {}
        for n_ in list(arms):
            t1 = time.time()
            try:
                z = arms[n_](); torch.cuda.synchronize()
                row["correctness"][n_] = D1.logit_metrics(z, oracle)
                del z
            except Exception as exc:
                row["errors"][n_] = {"stage": "build_or_first_call", "error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
                del arms[n_]
            row["build_seconds"][n_] = round(time.time() - t1, 2)
        del oracle
        torch.cuda.empty_cache()
        row["gate"] = D1.gate(row["correctness"])
        if "candidate" not in arms or not row["gate"]["pass"]:
            row["status"] = "tested_invalid"; row["gate_reasons"] = ["candidate missing or failed the correctness gate"]
            return row
        for _ in range(3):
            for fn in arms.values():
                fn()
        torch.cuda.synchronize()
        row["timing"] = {}
        for j, n_ in enumerate([n for n in arms if n != "candidate"]):
            try:
                row["timing"][n_] = P.timed_pair(impl, arms[n_], arms["candidate"], seed + 1000 * (j + 1),
                                                 args.rounds_initial, args.rounds_retest, args.samples)
            except Exception as exc:
                row["errors"][n_ + "_timing"] = {"error": repr(exc), "traceback": traceback.format_exc()[-3000:]}
        try:
            aa = impl.paired(arms["eager"], arms["eager"], rounds=args.rounds_retest, samples=args.samples, seed=seed + 9000)
            row["self_comparison_eager"] = statistics.median(aa["a_p50_ms"]) / statistics.median(aa["b_p50_ms"])
        except Exception as exc:
            row["errors"]["self_comparison"] = {"error": repr(exc)}
        row["seconds"] = round(time.time() - t0, 1)
        t = row["timing"]
        if t:
            row["fastest_baseline"] = min(t, key=lambda n: t[n]["baseline_p50_ms"])
            row["speedup_vs_fastest"] = min(x["speedup"] for x in t.values())
            row["initial_speedup_vs_fastest"] = min(x["initial_speedup"] for x in t.values())
            row["kept"] = bool(row["speedup_vs_fastest"] > WIN and row["initial_speedup_vs_fastest"] > WIN)
    except Exception as exc:
        row["status"] = "tested_invalid"; row["gate_reasons"] = [repr(exc)]
        row["errors"]["row"] = {"error": repr(exc), "traceback": traceback.format_exc()[-4000:]}
        return row
    finally:
        row["gpu_exclusivity"]["observations"] = monitor.finish()
        row["gpu_exclusivity"]["after"] = impl.gpu_snapshot()
    ex = row["gpu_exclusivity"]
    exclusive = bool(ex["before"].get("exclusive") and ex["after"].get("exclusive") and ex["observations"]
                     and all(x.get("exclusive") for x in ex["observations"]))
    complete = all(n in row.get("timing", {}) for n in ("eager", "compiled", "unfused"))
    if not exclusive:
        row["status"] = "tested_invalid"; row["gate_reasons"] = ["selected physical GPU was not exclusive"]
    elif not complete:
        row["status"] = "tested_invalid"; row["gate_reasons"] = ["a baseline arm is missing: " + ",".join(sorted(row["errors"]))]
    else:
        row["status"] = "tested_pass"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--shapes", default="1x256,1x1024,4x256,16x256,16x1024")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tune-layers", type=int, default=4)
    ap.add_argument("--rounds-initial", type=int, default=2)
    ap.add_argument("--rounds-retest", type=int, default=3)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--oracle-device", default="cuda:0", help="GPU of the FP32 oracle layer (cuda:1 = a second visible GPU)")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    import e1_rope_refined_impl as impl
    torch.set_num_threads(4)
    torch._dynamo.config.cache_size_limit = 512
    shapes = [tuple(int(x) for x in s.lower().split("x")) for s in args.shapes.split(",") if s]
    m, text = load(args.model_dir)
    cfg = text.config
    types = [layer.block_type for layer in text.layers]
    if any(getattr(layer.mlp, "gate_proj", None) is None for layer in text.layers):
        raise ValueError("this script expects a dense gate/up/down MLP in every layer")
    bl = Blocks(text)
    rec = {"schema": "osdi-e2e-decode-hybrid-v1", "script": "e2e_decode_hybrid.py", "candidate_variants": VARIANTS,
           "scope": "whole-model decode step of a hybrid-attention decoder; token mixers are the transformers modules in "
                    "every arm, the candidate fuses the MLP block only; all arms CUDA-graph replays",
           "environment": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                           "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
                           "triton": triton.__version__, "cuda": torch.version.cuda,
                           "compute_capability": list(torch.cuda.get_device_capability())},
           "source_hashes": {p.name: D1.sha(p) for p in (HERE / "e2e_decode_hybrid.py", HERE / "e2e_decode.py",
                                                        HERE / "decode_mlp.py", HERE / "e2e_prefill.py")},
           "protocol": {"shapes": shapes, "dtype": "bfloat16",
                        "inputs": ("windows of " + args.data.name) if args.data else "seeded random token ids",
                        "tune_layers": args.tune_layers, "rounds_initial": args.rounds_initial,
                        "rounds_retest": args.rounds_retest, "samples": args.samples, "win_threshold": WIN,
                        "autotune_arm": False, "cpu_threads": 4, "oracle_device": args.oracle_device, "gemm_configs": [list(c) for c in dm.CONFIGS]},
           "model": args.model_dir.name,
           "model_config": {"model_type": cfg.model_type, "layers": len(text.layers), "hidden": cfg.hidden_size,
                            "intermediate": cfg.intermediate_size, "linear_attention_layers": types.count("linear_attention"),
                            "full_attention_layers": types.count("full_attention"), "family": "hybrid",
                            "fused_sites": ["MLP block: norm prologue or separate norm, activation epilogue, residual epilogue"]},
           "rows": [], "status": "running", "publication_eligible": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for (B, T) in shapes:
        print(f"{args.model_dir.name} B={B} T={T}", flush=True)
        row = one_row(m, text, bl, impl, B, T, args, args.model_dir.name)
        rec["rows"].append(row)
        args.output.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        t = row.get("timing", {})
        print(json.dumps({"B": B, "T": T, "status": row["status"], "gate": (row.get("gate") or {}).get("pass"),
                          "shim": row.get("shim_vs_transformers_step"),
                          "err": {k: round(v["relative_l2"], 5) for k, v in row.get("correctness", {}).items()},
                          "speedup": {k: round(v["speedup"], 4) for k, v in t.items()},
                          "vs_fastest": row.get("speedup_vs_fastest"), "kept": row.get("kept"), "variant": row.get("variant"),
                          "errors": {k: v.get("error", "")[:400] for k, v in row["errors"].items()},
                          "reasons": row.get("gate_reasons")}), flush=True)
    rec["status"] = "tested_pass" if rec["rows"] and all(r["status"] == "tested_pass" for r in rec["rows"]) else "tested_invalid"
    rec["publication_eligible"] = rec["status"] == "tested_pass"
    args.output.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({"output": str(args.output), "status": rec["status"], "rows": len(rec["rows"])}), flush=True)


if __name__ == "__main__":
    main()
