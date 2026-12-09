#!/usr/bin/env python3
"""Whole-model decode step of the mixture-of-experts checkpoints (Qwen3-30B-A3B, Qwen3.5-35B-A3B), written 2026-12-06.

Same unit, oracle, gate, timing protocol, keep rule and receipt rows as e2e_decode_hybrid.py: one new token per
sequence over the cached state of T tokens, every arm a CUDA-graph replay.  What differs is the MLP site: each layer
routes every sequence to k of E experts (Qwen3.5 adds a shared expert that every sequence passes through).

  token mixer   the transformers modules (self_attn, or linear_attn / self_attn for Qwen3.5), unchanged, in EVERY arm;
  MoE block     n = RMSNorm(h);  h + sum_j w_j * (silu(n Wg_j^T) * (n Wu_j^T)) Wd_j^T  over the k routed experts j
    eager       the transformers step, unchanged.  With transformers 5.x the experts run as two grouped GEMMs
                (experts implementation "grouped_mm": sort by expert, static shapes), which a CUDA graph can capture.
    compiled    torch.compile(default) of the eager step.
    resolved    (extra baseline, when eager is the transformers block) the per-expert loop of transformers in plain
                PyTorch with the expert sets of this input resolved before capture (moe_route.py).
    unfused     per routed expert the two GEMM kernels of decode_mlp.py with prologue and epilogue off; norm,
                activation product, routing-weight scale and adds are separate kernels.
    candidate   per routed expert the two fused kernels of decode_mlp.py: gate/up GEMMs with the activation product as
                epilogue; down GEMM with the residual epilogue used as the accumulator over experts wherever an expert
                serves every row (always at batch 1, and for the shared expert).
  final norm and LM head: transformers, in every arm.

Routing.  The transformers expert loop of 4.5x reads the hit experts back to the host (nonzero / where), so it
cannot be captured; unfused, candidate and resolved therefore take the expert set of every sequence at every layer
from one transformers step on the same input, before capture.  The router GEMM and softmax still run inside these
arms and the routing weights are those of the arm's own hidden state; top-k selection and the sort by expert are NOT
part of their timed step, while they ARE part of eager and compiled.  A kept row would therefore have to be read with
that difference in mind; the row records both kinds of baseline.  If the transformers block cannot be captured
(--eager auto falls back, e.g. transformers 4.5x), eager and compiled are the resolved loop.

So a kept row here means that per-expert fusion of the MoE block pays in the whole step against the strongest of:
the transformers grouped step, its compiled form, the resolved PyTorch loop and the same kernels unfused.
"""
from __future__ import annotations

import argparse, copy, gc, inspect, json, os, platform, statistics, sys, time, traceback
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import moe_route as R            # noqa: E402

VARIANTS = {"act_res": "activation epilogue; residual epilogue accumulates over experts that serve every row",
            "act": "activation epilogue only (no expert serves every row at this shape)"}


def load(model_dir):
    """Returns the model, its text decoder and what the loader reported.  A checkpoint tensor that the model did not
    take, or a model tensor that the checkpoint did not fill, would leave randomly initialized weights on which
    every arm still agrees with every other one, so missing decoder weights stop the run here."""
    from transformers import AutoModelForCausalLM
    m, info = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, local_files_only=True,
                                                   output_loading_info=True)
    text = m.model if hasattr(m.model, "layers") else m.model.language_model
    missing = sorted(info.get("missing_keys") or [])
    loading = {"missing_keys": len(missing), "missing_sample": missing[:5],
               "unexpected_keys": len(info.get("unexpected_keys") or []),
               "mismatched_keys": len(info.get("mismatched_keys") or []),
               "error_msgs": [str(e)[:200] for e in (info.get("error_msgs") or [])][:5]}
    if [k for k in missing if k != "lm_head.weight"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise RuntimeError(f"checkpoint did not fill the model: {loading}")
    m.to("cuda").eval()
    return m, text, loading


class StepCache:
    """What the modules need from a cache during one cached single-token step; nothing is appended or stored.
    (Same object as in e2e_decode_hybrid.py; repeated here so that the CPU checks need no Triton.)"""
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


def block_type(layer):
    return getattr(layer, "block_type", "full_attention")


def kv_of(pkv, i):
    """Keys and values of layer i in the cache classes of transformers 4.5x and 5.x."""
    if hasattr(pkv, "layers"):
        return pkv.layers[i].keys, pkv.layers[i].values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[i], pkv.value_cache[i]
    return pkv[i][0], pkv[i][1]


def prefill_state(text, ids, T):
    out = text(input_ids=ids[:, :T], use_cache=True)
    pkv = out.past_key_values
    conv, rec, keys, values = {}, {}, {}, {}
    for i, layer in enumerate(text.layers):
        if block_type(layer) == "linear_attention":
            conv[i] = pkv.get_conv_state(i, state_idx=0).clone()
            rec[i] = pkv.get_recurrent_state(i, state_idx=0).clone()
        else:
            k, v = kv_of(pkv, i)
            keys[i], values[i] = k.contiguous(), v.contiguous()
    return StepCache(conv, rec, keys, values, T), pkv, out.last_hidden_state[:, -1]


def positions(text, h1, B, T):
    """Rotary tables of position T: Qwen3.5 text decoders take three position streams, Qwen3-MoE one."""
    shape = (3, B, 1) if hasattr(text.layers[0], "block_type") else (B, 1)
    ids = torch.full(shape, T, device=h1.device, dtype=torch.long)
    return tuple(t.detach() for t in text.rotary_emb(h1, ids))


def make_step(m, text, cache, pos, mlp, wrap=None):
    """mlp(i, layer, h2d) -> h2d including the residual; None = the transformers block.
    wrap: applied to the embedding, to each layer function and to the head (torch.compile piece by piece)."""
    hybrid = hasattr(text.layers[0], "block_type")
    full = [layer for layer in text.layers if block_type(layer) == "full_attention"]
    kv = "past_key_values" if "past_key_values" in inspect.signature(full[0].self_attn.forward).parameters else "past_key_value"

    def layer_fn(i, layer):
        def run(h):
            x = layer.input_layernorm(h)
            if block_type(layer) == "linear_attention":
                x = layer.linear_attn(hidden_states=x, cache_params=cache, attention_mask=None)
            elif hybrid:
                x = layer.self_attn(hidden_states=x, attention_mask=None, position_ids=None, past_key_values=cache,
                                    position_embeddings=pos)[0]
            else:
                x = layer.self_attn(hidden_states=x, attention_mask=None, position_embeddings=pos, **{kv: cache})[0]
            h = h + x
            if mlp is None:
                y = layer.mlp(layer.post_attention_layernorm(h))
                return h + (y[0] if isinstance(y, tuple) else y)
            return mlp(i, layer, h[:, 0].contiguous())[:, None, :]
        return run

    fns = [layer_fn(i, layer) for i, layer in enumerate(text.layers)]
    embed = lambda new: text.embed_tokens(new)[:, None, :]          # noqa: E731
    head = lambda h: m.lm_head(text.norm(h))[:, 0]                  # noqa: E731
    if wrap is not None:
        embed, head, fns = wrap(embed), wrap(head), [wrap(f) for f in fns]

    def step(new):
        h = embed(new)
        for f in fns:
            h = f(h)
        return head(h)
    return step


def norm_gain(norm, eps):
    """FP32 gain g with norm(x) = x * rsqrt(mean(x^2) + eps) * g.  The Qwen3-MoE norm multiplies by its weight, the
    Qwen3.5 norm by 1 + weight; which one is decided by evaluating the module, not by its name."""
    w = norm.weight.detach().float()
    x = torch.sin(torch.arange(4 * w.numel(), device=w.device, dtype=torch.float32)).reshape(4, -1) * 3.0
    ref = norm(x).float()
    base = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    err = {"weight": float((ref - base * w).abs().max()), "1+weight": float((ref - base * (1.0 + w)).abs().max())}
    kind = min(err, key=err.get)
    if err[kind] > 2e-2 * float(ref.abs().max()):
        raise RuntimeError(f"the norm module matches neither gain convention: {err}")
    return (w if kind == "weight" else 1.0 + w).contiguous(), kind


class MoeBlocks:
    """The MoE block per routed expert on the kernels of decode_mlp.py (dm), for the routing set by set_routes()."""
    def __init__(self, text, dm, comp=None):
        self.dm, self.eps, self.layers = dm, float(text.config.rms_norm_eps), text.layers
        self.lay = [R.Layout(layer.mlp) for layer in text.layers]
        gains = [norm_gain(layer.post_attention_layernorm, self.eps) for layer in text.layers]
        self.G, self.gain_kind = [g for g, _ in gains], sorted({k for _, k in gains})
        eps = self.eps
        comp = comp or (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, mode="default"))
        self.norm = comp(lambda x, g: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * g).to(x.dtype))
        self.act = comp(lambda a, b: F.silu(a) * b)
        self.scale = comp(lambda a, w: a * w)                  # w [rows, 1]: routing weight or shared-expert gate
        self.add = comp(lambda a, b: a + b)
        self.routes = None

    def set_routes(self, routes):
        self.routes = routes

    def resolved(self, i, layer, x):
        """The transformers expert loop in plain PyTorch on the resolved routing (transformers norm)."""
        idx, groups = self.routes[i]
        return x + R.eager_block(self.lay[i], layer.post_attention_layernorm(x), idx, groups)

    def unfused(self, i, x, cfg):
        dm, lay, g = self.dm, self.lay[i], self.G[i]
        idx, groups = self.routes[i]
        n = self.norm(x, g)
        w = R.weights(n, lay, idx)
        acc = torch.zeros_like(x)
        for e, tok, flat, full in groups:
            wg, wu = lay.gate_up(e)
            a, b = dm.gate_up(n if full else n.index_select(0, tok), g, wg, wu, cfg["gate_up"], False, False, self.eps)
            o = dm.down(self.act(a, b), lay.down(e), x, cfg["down"], False)
            acc.index_add_(0, tok, self.scale(o, w.index_select(0, flat)[:, None]))
        if lay.shared:
            sg, wg, wu, wd = lay.shared_weights()
            a, b = dm.gate_up(n, g, wg, wu, cfg["gate_up"], False, False, self.eps)
            o = dm.down(self.act(a, b), wd, x, cfg["down"], False)
            acc = self.add(acc, self.scale(o, torch.sigmoid(F.linear(n, sg))))
        return self.add(x, acc)

    def candidate(self, i, x, cfg):
        dm, lay, g = self.dm, self.lay[i], self.G[i]
        idx, groups = self.routes[i]
        n = self.norm(x, g)
        w = R.weights(n, lay, idx)
        acc = None
        for e, tok, flat, full in groups:
            wg, wu = lay.gate_up(e)
            p, _ = dm.gate_up(n if full else n.index_select(0, tok), g, wg, wu, cfg["gate_up"], True, False, self.eps, norm=False)
            p = self.scale(p, w.index_select(0, flat)[:, None])
            if full and acc is not None:
                acc = dm.down(p, lay.down(e), acc, cfg["down"], True)        # residual epilogue = accumulate
            elif full:
                acc = dm.down(p, lay.down(e), x, cfg["down"], False)
            else:
                if acc is None:
                    acc = torch.zeros_like(x)
                acc.index_add_(0, tok, dm.down(p, lay.down(e), x, cfg["down"], False))
        if lay.shared:
            sg, wg, wu, wd = lay.shared_weights()
            p, _ = dm.gate_up(n, g, wg, wu, cfg["gate_up"], True, False, self.eps, norm=False)
            p = self.scale(p, torch.sigmoid(F.linear(n, sg)))
            acc = dm.down(p, wd, acc, cfg["down"], True)
        return self.add(x, acc)


def resolve_routes(text, bl, step, new):
    """One transformers step on this input: the expert set of every sequence at every layer, and how far the
    resolved loop is from the transformers block on the block's own input."""
    seen, hooks = {}, []
    for i, layer in enumerate(text.layers):
        def pre(mod, args, i=i):
            seen[i] = {"n": args[0].detach().reshape(-1, args[0].shape[-1]).clone()}
        def post(mod, args, out, i=i):
            o = out[0] if isinstance(out, tuple) else out
            seen[i]["out"] = o.detach().reshape(-1, o.shape[-1]).clone()
        def router(mod, args, out, i=i):
            if isinstance(out, tuple) and len(out) == 3:
                seen[i]["idx"] = out[2].detach().clone()
        hooks += [layer.mlp.register_forward_pre_hook(pre), layer.mlp.register_forward_hook(post),
                  layer.mlp.gate.register_forward_hook(router)]
    try:
        step(new)
    finally:
        for hk in hooks:
            hk.remove()
    routes, hit, nfull, worst, same = [], [], 0, 0.0, None
    for i in range(len(text.layers)):
        n, lay = seen[i]["n"], bl.lay[i]
        idx = R.topk(n, lay)
        if "idx" in seen[i]:                        # the selection of the transformers router itself
            ok = bool((idx.sort(-1).values == seen[i]["idx"].reshape(idx.shape).sort(-1).values).all())
            same = ok if same is None else (same and ok)
            idx = seen[i]["idx"].reshape(idx.shape)
        groups = R.resolve(idx)
        mine, ref = R.eager_block(lay, n, idx, groups).float(), seen[i]["out"].float()
        worst = max(worst, float((mine - ref).norm() / ref.norm().clamp_min(1e-30)))
        hit.append(len(groups)); nfull += sum(1 for g in groups if g[3])
        routes.append((idx, groups))
    info = {"source": "one transformers step on the same input, before capture",
            "experts_hit_per_layer": {"min": min(hit), "mean": round(statistics.mean(hit), 2), "max": max(hit)},
            "expert_groups": sum(hit), "groups_serving_every_row": nfull,
            "topk_equals_transformers_router": same,
            "resolved_block_vs_transformers_block_relative_l2_max": worst}
    if worst > 2e-2:
        raise RuntimeError(f"the resolved expert loop does not reproduce the transformers MoE block: {info}")
    return routes, info


def tune(bl, x0, sub, impl, fused):
    """Coordinate search over the tiles of the two GEMM kernels on a chain of the MoE blocks of the first layers."""
    dm = bl.dm
    best, log = {"gate_up": dm.DEFAULT, "down": dm.DEFAULT}, {}
    def chain(cfg):
        def run():
            h = x0
            for i in sub:
                h = bl.candidate(i, h, cfg) if fused else bl.unfused(i, h, cfg)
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


def set_experts(m, text, name):
    """Select the experts implementation of transformers 5.x (grouped_mm, batched_mm, eager) for this model."""
    try:
        m.set_experts_implementation(name)
    except Exception:                                           # noqa: BLE001
        text.config._experts_implementation = name
    if getattr(text.config, "_experts_implementation", None) != name:
        raise RuntimeError(f"experts implementation is {getattr(text.config, '_experts_implementation', None)}, wanted {name}")


def undo_failed_capture(graph, stream_before):
    """Put the process back into the state it had before a CUDA-graph capture that failed.

    torch.cuda.graph.__exit__ calls capture_end() and only then leaves the capture stream, and CUDAGraph::capture_end
    ends the capture state of the caching allocator only after cudaStreamEndCapture has succeeded (PyTorch 2.10).  A
    capture that fails (the grouped GEMM of the transformers MoE block on SM80: cudaErrorStreamCaptureInvalidated)
    therefore leaves, for the rest of the process, (a) the capture stream as the current stream, so that memory which
    was allocated on the default stream (the checkpoint) is not reused once it has been freed, and (b) the allocator
    in capture state, in which it does not release its cache when the GPU is full.  On an 80 GB GPU the FP32 oracle of
    the next row, which moves every layer off the GPU and back, then runs out of memory with tens of GiB cached
    (2026-12-06, A100: rows 2-5 of both MoE checkpoints).  Returns what was undone, for the receipt."""
    done = {}
    try:
        torch.cuda.synchronize()
    except Exception:                                           # noqa: BLE001
        pass
    try:
        left = torch.cuda.current_stream() != stream_before
        if left:
            torch.cuda.set_stream(stream_before)
        done["capture_stream_was_left_current"] = bool(left)
    except Exception as exc:                                    # noqa: BLE001
        done["stream"] = repr(exc)[:200]
    try:
        dev, pool = torch.cuda.current_device(), graph.pool()
        torch._C._cuda_endAllocateToPool(dev, pool)             # raises if capture_end() did end the capture state
        torch._C._cuda_releasePool(dev, pool)
        done["allocator_capture_state_was_left"] = True
    except Exception as exc:                                    # noqa: BLE001
        done["allocator_capture_state_was_left"] = False
        done["allocator"] = repr(exc)[:200]
    done["current_stream_is_default"] = bool(torch.cuda.current_stream() == torch.cuda.default_stream())
    return done


def can_capture(fn, impl, ref):
    """Whether fn can be captured and replayed as a CUDA graph with the output of the plain call.
    Returns (captured, reason, what was undone after a failed capture or None).  The capture is impl.capture with
    the clean-up of undo_failed_capture, which impl.capture does not need for the arms that are timed."""
    graph, before = None, torch.cuda.current_stream()
    try:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn()
        torch.cuda.synchronize()
        graph.replay(); torch.cuda.synchronize()
        err = float((out.float() - ref.float()).abs().max())
        del graph, out
        return (err == 0.0), (None if err == 0.0 else f"replay differs from the plain call by {err}"), None
    except Exception as exc:                                    # noqa: BLE001
        why = repr(exc)[:400]
        undone = undo_failed_capture(graph, before) if graph is not None else None
        del graph
        return False, why, undone


def one_row(m, text, bl, impl, B, T, args, name, mods):
    D1, P, E, H, dm = mods
    WIN = D1.WIN
    seed = 6301 + 131 * B + 3 * T
    row = {"model": name, "B": B, "T": T, "seed": seed, "status": "running", "errors": {},
           "gpu_exclusivity": {"before": impl.gpu_snapshot()}}
    monitor = impl.ExclusiveMonitor(); monitor.start()
    default_impl = args.default_experts
    try:
        if torch.cuda.current_stream() != torch.cuda.default_stream():   # a capture failed in an earlier row, see undo_failed_capture
            torch.cuda.set_stream(torch.cuda.default_stream()); row["current_stream_reset_to_default"] = True
        torch._dynamo.reset(); gc.collect(); torch.cuda.empty_cache()
        if default_impl is not None:
            set_experts(m, text, default_impl)       # a previous row may have switched to batched_mm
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
        oracle = H.oracle_logits(m, text, ids, args.oracle_device)
        cache, pkv, last = prefill_state(text, ids, T)
        # how well the loaded weights predict the token that the step consumes (ln(vocabulary) = untrained)
        row["prompt_next_token_loss"] = {"mean_cross_entropy": float(F.cross_entropy(m.lm_head(last).float(), new)),
                                         "sequences": B, "ln_vocabulary": round(float(torch.log(torch.tensor(float(text.config.vocab_size)))), 3)}
        del last
        h1 = text.embed_tokens(new)[:, None, :]
        pos = positions(text, h1, B, T)
        tf_step = make_step(m, text, cache, pos, None)
        routes, row["routing"] = resolve_routes(text, bl, tf_step, new)
        bl.set_routes(routes)
        resolved = make_step(m, text, cache, pos, bl.resolved)
        # the shim against the transformers cached step on a copy of the real cache, and idempotence of the step
        z1 = tf_step(new)
        ref = m.lm_head(text(input_ids=new[:, None], past_key_values=copy.deepcopy(pkv), use_cache=True).last_hidden_state)[:, 0]
        z2 = tf_step(new)
        zr = resolved(new)
        rl2 = lambda a: float((a.float() - ref.float()).norm() / ref.float().norm())   # noqa: E731
        row["shim_vs_transformers_step"] = {"relative_l2": rl2(z1), "repeat_max_abs_diff": float((z1.float() - z2.float()).abs().max()),
                                            "resolved_relative_l2": rl2(zr)}
        s = row["shim_vs_transformers_step"]
        if s["relative_l2"] > 1e-3 or s["repeat_max_abs_diff"] != 0.0 or s["resolved_relative_l2"] > 5e-2:
            raise RuntimeError(f"the step does not reproduce the transformers cached step: {s}")
        mode, used = args.eager, default_impl
        if mode == "auto":
            # the transformers step as loaded; if a CUDA graph cannot capture it (grouped GEMM on this GPU or
            # PyTorch), the same step with the batched-GEMM experts of transformers; otherwise the resolved loop
            ok, why, undone = can_capture(lambda: tf_step(new), impl, z1)
            tried, cleanup = {str(default_impl): why}, {}
            if undone is not None:
                cleanup[str(default_impl)] = undone
            if not ok and bl.lay[0].stacked and default_impl not in (None, "batched_mm"):
                try:
                    set_experts(m, text, "batched_mm")
                    zb = tf_step(new)
                    dist = rl2(zb)
                    ok, why, undone = can_capture(lambda: tf_step(new), impl, zb)
                    if undone is not None:
                        cleanup["batched_mm"] = undone
                    if ok and dist > 1e-2:
                        ok, why = False, f"batched_mm step is {dist} from the transformers cached step"
                    del zb
                except Exception as exc:                        # noqa: BLE001
                    ok, why = False, repr(exc)[:400]
                tried["batched_mm"] = why
                if ok:
                    used = "batched_mm"
                else:
                    set_experts(m, text, default_impl)
            mode = "transformers" if ok else "resolved"
            row["transformers_step_capture"] = {"captured": ok, "attempts": tried}
            if cleanup:
                row["transformers_step_capture"]["after_failed_capture"] = cleanup
        row["eager_arm"] = mode
        row["experts_implementation"] = used if mode == "transformers" else "resolved loop (moe_route.py)"
        del pkv, ref, z1, z2, zr
        torch.cuda.empty_cache()

        sub = list(range(args.tune_layers))
        x0 = h1[:, 0].contiguous()
        for _ in range(3):
            for i in sub:
                bl.unfused(i, x0, {"gate_up": dm.DEFAULT, "down": dm.DEFAULT})
        torch.cuda.synchronize()
        variant = "act_res" if (row["routing"]["groups_serving_every_row"] or bl.lay[0].shared) else "act"
        cfg_c, log_c, ms_c = tune(bl, x0, sub, impl, True)
        cfg_u, log_u, _ = tune(bl, x0, sub, impl, False)
        row["variants_ms"], row["variant"] = {variant: ms_c}, variant
        row["config"] = {"variant": variant, "candidate": {k: list(v) for k, v in cfg_c.items()}, "unfused": {k: list(v) for k, v in cfg_u.items()}}
        row["tuning"] = {"candidate": {variant: log_c}, "unfused": log_u}
        row["tune_seconds"] = round(time.time() - t0, 1)

        comp = lambda fn: torch.compile(fn, dynamic=False, mode="default")              # noqa: E731
        if mode == "transformers":
            eager, compiled = tf_step, comp(tf_step)
        else:   # the resolved loop; one graph per layer (the whole step is tens of thousands of nodes at batch 16)
            eager, compiled = resolved, make_step(m, text, cache, pos, bl.resolved, wrap=comp)
        arms = {"eager": lambda: eager(new), "compiled": lambda: compiled(new)}
        if mode == "transformers":
            arms["resolved"] = lambda: resolved(new)
        unf = make_step(m, text, cache, pos, lambda i, layer, x: bl.unfused(i, x, cfg_u))
        cand = make_step(m, text, cache, pos, lambda i, layer, x: bl.candidate(i, x, cfg_c))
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
    need = ("eager", "compiled", "unfused") + (("resolved",) if row.get("eager_arm") == "transformers" else ())
    complete = all(n in row.get("timing", {}) for n in need)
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
    ap.add_argument("--eager", choices=("auto", "transformers", "resolved"), default="auto",
                    help="eager/compiled arm: the transformers MoE block, or the resolved loop; auto = transformers if a CUDA graph captures it")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    import transformers, triton
    import decode_mlp as dm, e2e_decode as D1, e2e_prefill as P, e2e_decode2 as E, e2e_decode_hybrid as H
    import e1_rope_refined_impl as impl
    torch.set_num_threads(4)
    torch._dynamo.config.cache_size_limit = 512
    shapes = [tuple(int(x) for x in s.lower().split("x")) for s in args.shapes.split(",") if s]
    m, text, loading = load(args.model_dir)
    cfg = text.config
    types = [block_type(layer) for layer in text.layers]
    if any(getattr(layer.mlp, "experts", None) is None for layer in text.layers):
        raise ValueError("this script expects a mixture-of-experts block in every layer")
    bl = MoeBlocks(text, dm)
    lay = bl.lay[0]
    args.default_experts = getattr(cfg, "_experts_implementation", None)
    rec = {"schema": "osdi-e2e-decode-moe-v1", "script": "e2e_decode_moe.py", "candidate_variants": VARIANTS,
           "scope": "whole-model decode step of a mixture-of-experts decoder; token mixers are the transformers modules in "
                    "every arm; eager and compiled run the transformers MoE block (routing computed inside the step) "
                    "unless the row says eager_arm=resolved; resolved, unfused and candidate run per routed expert with "
                    "the expert sets of the input resolved before capture (router GEMM and softmax still inside the "
                    "step, top-k and sort by expert not); the candidate fuses the MoE block only; all arms CUDA-graph replays",
           "environment": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                           "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
                           "triton": triton.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
                           "compute_capability": list(torch.cuda.get_device_capability())},
           "source_hashes": {p.name: D1.sha(p) for p in (HERE / "e2e_decode_moe.py", HERE / "moe_route.py",
                                                        HERE / "e2e_decode_hybrid.py", HERE / "e2e_decode.py",
                                                        HERE / "decode_mlp.py", HERE / "e2e_prefill.py")},
           "protocol": {"shapes": shapes, "dtype": "bfloat16",
                        "inputs": ("windows of " + args.data.name) if args.data else "seeded random token ids",
                        "tune_layers": args.tune_layers, "rounds_initial": args.rounds_initial,
                        "rounds_retest": args.rounds_retest, "samples": args.samples, "win_threshold": D1.WIN,
                        "autotune_arm": False, "cpu_threads": 4, "oracle_device": args.oracle_device,
                        "eager": args.eager, "gemm_configs": [list(c) for c in dm.CONFIGS]},
           "model": args.model_dir.name, "loading": loading,
           "model_config": {"model_type": cfg.model_type, "layers": len(text.layers), "hidden": cfg.hidden_size,
                            "intermediate": lay.I, "experts": lay.E, "experts_per_token": lay.k,
                            "shared_expert": lay.shared, "expert_weight_layout": "stacked" if lay.stacked else "list",
                            "experts_implementation": getattr(cfg, "_experts_implementation", None),
                            "norm_gain": bl.gain_kind,
                            "linear_attention_layers": types.count("linear_attention"),
                            "full_attention_layers": types.count("full_attention"), "family": "moe",
                            "fused_sites": ["MoE block per routed expert: activation epilogue, residual epilogue as accumulator"]},
           "rows": [], "status": "running", "publication_eligible": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for (B, T) in shapes:
        print(f"{args.model_dir.name} B={B} T={T}", flush=True)
        row = one_row(m, text, bl, impl, B, T, args, args.model_dir.name, (D1, P, E, H, dm))
        rec["rows"].append(row)
        args.output.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        t = row.get("timing", {})
        print(json.dumps({"B": B, "T": T, "status": row["status"], "gate": (row.get("gate") or {}).get("pass"),
                          "eager_arm": row.get("eager_arm"), "experts": row.get("experts_implementation"),
                          "prompt_loss": (row.get("prompt_next_token_loss") or {}).get("mean_cross_entropy"),
                          "shim": row.get("shim_vs_transformers_step"),
                          "routing": row.get("routing"),
                          "err": {k: round(v["relative_l2"], 5) for k, v in row.get("correctness", {}).items()},
                          "base_ms": {k: round(v["baseline_p50_ms"], 3) for k, v in t.items()},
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
