#!/usr/bin/env python3
"""Whole-model training step with the fused loss, split over TWO NODES (2026-11-28).

Why this exists.  train_step_ce.py puts one model copy on the GPUs of one machine.  Qwen3.5-35B-A3B with AdamW
needs weights + gradients + two FP32 optimizer states; the largest shard is about 97 GiB on four A800s and does
not fit.  Over eight GPUs the same shard is about 48 GiB, but the eight GPUs of this cluster are four in each of
two containers, so one process cannot see them all.  This script runs one process per node:

    rank 0 (node A): the embedding and the first half of the decoder layers, spread over its four local GPUs
    rank 1 (node B): the second half, the final norm and the LM head, spread over its four local GPUs

The pipeline boundary carries one tensor per step in each direction (the hidden state [B, S, H], about 2 MiB at
1x512 for this model, and its gradient), over gloo through host memory.  At 0.2 ms node-to-node latency this is
negligible beside a step of several seconds, so the step time stays comparable with the single-node rows; the
receipt records the measured transfer time so that this can be checked rather than assumed.

What is unchanged from train_step_ce.py: the arms (reference = PyTorch loss, candidate = lmhead_kernels
fused_cross_entropy), gate version 2 and its two-arm record, the FP32 oracle, randomized paired timing with an
initial measurement and a retest, the A/A pair, the loss trajectory and the held-out loss.  The per-parameter
gradient statistics are computed on the rank that owns the parameter and gathered to rank 0, which writes one
receipt with the same schema as the single-node script (schema name marks the pipeline).

What IS different, and is recorded in the receipt:
  * the reference loss is built explicitly (logits.float(), shifted labels, cross_entropy with ignore_index)
    instead of calling model(labels=...), because the model halves are run separately.  The candidate uses the
    same logits tensor and the same shifted labels, so the pair stays matched.
  * step time is wall clock between synchronizations of all GPUs of both nodes (CUDA events cannot span nodes).

    rank 0:  MASTER_ADDR=<node A ip> MASTER_PORT=29500 RANK=0 WORLD_SIZE=2 python train_step_ce_pp.py --model-dir ... --output ...
    rank 1:  MASTER_ADDR=<node A ip> MASTER_PORT=29500 RANK=1 WORLD_SIZE=2 python train_step_ce_pp.py --model-dir ... --output ...
Both ranks need identical arguments.  Only rank 0 writes the receipt.
"""
from __future__ import annotations

import argparse, copy, gc, json, math, os, platform, random, statistics, sys, time, traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import lmhead_kernels as K          # noqa: E402
import train_step_ce as T           # noqa: E402

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "2"))
IS_HEAD = None                      # set in main(): True on the rank that owns the LM head


def log(*a):
    print(f"[rank {RANK}]", *a, flush=True)


# ----------------------------------------------------------------------------- the two halves
def load_half(model_dir, dtype, gpus, split):
    """Loads the checkpoint and keeps only this rank's layers, spread over the local GPUs.

    split is the number of layers rank 0 keeps.  Rank 0 also keeps the embedding and replaces the final norm by
    an identity (the norm belongs to the last stage).  Rank 1 keeps the rest, the norm and the head.
    """
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, local_files_only=True)
    text = m.language_model if (not hasattr(m, "lm_head") and hasattr(getattr(m, "language_model", None), "lm_head")) else m
    layers = text.model.layers
    n = len(layers)
    keep = list(range(0, split)) if RANK == 0 else list(range(split, n))
    kept = torch.nn.ModuleList([layers[i] for i in keep])
    # drop what this rank does not own before anything reaches a GPU
    text.model.layers = kept
    cfg = text.model.config
    lt = getattr(cfg, "layer_types", None)
    if lt is not None:
        # the model picks a mask with config.layer_types[i], i being the index in self.layers; after the split
        # that index is local to this rank, so the list has to be cut the same way
        cfg.layer_types = list(lt)[0:split] if RANK == 0 else list(lt)[split:]
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if RANK == 0:
        text.model.norm = torch.nn.Identity()
        text._modules.pop("lm_head", None)      # the head belongs to the last stage
        text.lm_head = None
    else:
        text.model.embed_tokens = torch.nn.Identity()
    gc.collect()
    T.GPUS = gpus
    body = text.model
    # spread() expects a causal-LM wrapper; place the pieces directly instead
    where = _layer_gpus(kept, gpus, RANK)
    _place(text, body, kept, where, gpus)
    text.kf_stage, text.kf_split, text.kf_layers = RANK, split, len(kept)
    return text, body, keep


def _layer_gpus(layers, gpus, rank):
    sizes = [sum(p.numel() for p in l.parameters()) for l in layers]
    share = sum(sizes) / gpus
    out, g, load = [], 0, 0.0
    for i, s in enumerate(sizes):
        left = len(sizes) - i
        if g < gpus - 1 and (left <= gpus - 1 - g or (load > 0 and abs(load + s - share) > abs(load - share))):
            g += 1; load = 0.0
        out.append(g); load += s
    return out


def _mover(dev):
    def mv(v):
        if torch.is_tensor(v):
            return v.to(dev)
        if isinstance(v, tuple):
            return tuple(mv(x) for x in v)
        if isinstance(v, dict):
            return {k: mv(x) for k, x in v.items()}
        return v
    return lambda mod, args, kwargs: (tuple(mv(a) for a in args), {k: mv(v) for k, v in kwargs.items()})


def _place(text, body, layers, where, gpus):
    first, last = "cuda:0", f"cuda:{gpus - 1}"
    for mod, dev in ((body.embed_tokens, first), (getattr(body, "rotary_emb", None), first)):
        if mod is not None and not isinstance(mod, torch.nn.Identity):
            mod.to(dev); mod.register_forward_pre_hook(_mover(dev), with_kwargs=True)
    for i, l in enumerate(layers):
        dev = f"cuda:{where[i]}"
        l.to(dev); l.register_forward_pre_hook(_mover(dev), with_kwargs=True)
    if not isinstance(body.norm, torch.nn.Identity):
        body.norm.to(last); body.norm.register_forward_pre_hook(_mover(last), with_kwargs=True)
    if RANK == 1 and getattr(text, "lm_head", None) is not None:
        text.lm_head.to(last); text.lm_head.register_forward_pre_hook(_mover(last), with_kwargs=True)


# ----------------------------------------------------------------------------- pipeline primitives
XFER = {"forward_s": 0.0, "backward_s": 0.0, "calls": 0}


def _send(t):
    t0 = time.perf_counter()
    dist.send(t.detach().to("cpu", torch.float32).contiguous(), dst=1 - RANK)
    return time.perf_counter() - t0


def _recv(shape):
    buf = torch.empty(shape, dtype=torch.float32)
    t0 = time.perf_counter()
    dist.recv(buf, src=1 - RANK)
    return buf, time.perf_counter() - t0


def pipe_loss(stage, ids, fused, dtype, body=None):
    """One forward of the whole model across both ranks.
    Returns (loss, handle) on the head rank and (None, handle) on the first rank; handle.backward() completes the
    pass on both ranks.  `fused` selects the candidate loss kernel, otherwise the PyTorch reference loss."""
    text = stage[0]
    body = body if body is not None else stage[1]
    B, S = ids.shape
    H = int(body.config.hidden_size)
    if RANK == 0:
        h = body(input_ids=ids.to("cuda:0")).last_hidden_state          # norm is an Identity on this rank
        XFER["forward_s"] += _send(h); XFER["calls"] += 1
        return None, _Stage0Handle(h, (B, S, H))
    recv, dt = _recv((B, S, H))
    XFER["forward_s"] += dt; XFER["calls"] += 1
    h0 = recv.to("cuda:0", dtype).requires_grad_(True)
    out = body(inputs_embeds=h0).last_hidden_state                       # layers + final norm
    w = text.lm_head.weight
    hs = out.reshape(-1, out.shape[-1]).to(w.device)
    labels = F.pad(ids.to(w.device), (0, 1), value=K.IGNORE)[:, 1:].reshape(-1)
    if fused:
        with torch.cuda.device(hs.device):
            loss = K.fused_cross_entropy(F.linear(hs, w), labels, 1.0 / (B * (S - 1)))
    else:
        loss = F.cross_entropy(F.linear(hs, w).float(), labels, ignore_index=K.IGNORE)
    return loss, _Stage1Handle(loss, h0)


class _Stage0Handle:
    def __init__(self, h, shape): self.h, self.shape = h, shape
    def backward(self):
        g, dt = _recv(self.shape)
        XFER["backward_s"] += dt
        self.h.backward(g.to(self.h.device, self.h.dtype))
        self.h = None


class _Stage1Handle:
    def __init__(self, loss, h0): self.loss, self.h0 = loss, h0
    def backward(self):
        self.loss.backward()
        XFER["backward_s"] += _send(self.h0.grad)
        self.loss = self.h0 = None


def sync_all(gpus):
    for d in range(gpus):
        torch.cuda.synchronize(d)


def gather_stats(local):
    """Collects the per-parameter dictionaries of both ranks on rank 0 (parameter names do not collide)."""
    box = [None, None]
    dist.all_gather_object(box, local)
    out = {}
    for i, part in enumerate(box):
        for k, v in (part or {}).items():
            out[f"stage{i}.{k}"] = v
    return out


def bcast_float(x):
    t = torch.tensor([float(x if x is not None else float("nan"))])
    dist.broadcast(t, src=1)
    return float(t.item())


# ----------------------------------------------------------------------------- one arm
def arm(stage, ids, fused, go, gr, keep=None, body=None):
    """A backward pass over both ranks, reduced to per-parameter numbers on the owning rank."""
    text = stage[0]
    text.zero_grad(set_to_none=True)
    loss, handle = pipe_loss(stage, ids, fused, stage[3], body)
    handle.backward()
    st, kept = {}, ({} if keep else None)
    for n, p in text.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        e = {"n2": float(g.pow(2).sum())}
        if go is not None and n in go:
            o = go[n].to(g.device)
            e["err_orc"] = float((g - o).norm() / o.norm().clamp_min(1e-30))
            e["d2_orc"] = float((g - o).pow(2).sum()); e["o2"] = float(o.pow(2).sum()); e["elements"] = int(o.numel())
            del o
        if gr is not None and n in gr:
            r = gr[n].to(g.device).float()
            e["rel_ref"] = float((g - r).norm() / r.norm().clamp_min(1e-30))
            e["d2_ref"] = float((g - r).pow(2).sum())
            del r
        st[n] = e
        if keep:
            kept[n] = p.grad.detach().clone() if keep == "cuda" else p.grad.detach().to(keep)
        del g
    text.zero_grad(set_to_none=True)
    return bcast_float(float(loss) if loss is not None else None), st, kept


def step_fn(stage, opt, fused):
    def run(ids):
        opt.zero_grad(set_to_none=True)
        loss, handle = pipe_loss(stage, ids, fused, stage[3])
        handle.backward()
        opt.step()
        return float(loss) if loss is not None else float("nan")
    return run


def paired_steps(stage, run_a, run_b, batches, warmup, seed):
    """Randomized pairs; both ranks follow the same order because the seed is the same."""
    gpus = stage[2]
    rng = random.Random(seed)
    ta, tb, la, lb = [], [], [], []
    for i, ids in enumerate(batches):
        order = ((run_a, ta, la), (run_b, tb, lb)) if rng.getrandbits(1) else ((run_b, tb, lb), (run_a, ta, la))
        for fn, ts, ls in order:
            dist.barrier(); sync_all(gpus)
            t0 = time.perf_counter()
            loss = fn(ids)
            sync_all(gpus); dist.barrier()
            dt = (time.perf_counter() - t0) * 1e3
            if i >= warmup:
                ts.append(dt)
            ls.append(bcast_float(loss))
    pr = sorted(x / y for x, y in zip(ta, tb))
    paired = {"median": statistics.median(pr), "q25": pr[len(pr) // 4], "q75": pr[(3 * len(pr)) // 4], "n": len(pr)}
    return {"reference_ms": ta, "candidate_ms": tb, "paired_ratio": paired, "reference_p50_ms": statistics.median(ta),
            "candidate_p50_ms": statistics.median(tb), "speedup": statistics.median(ta) / statistics.median(tb),
            "reference_losses": la, "candidate_losses": lb,
            "loss_max_abs_diff": max(abs(x - y) for x, y in zip(la, lb)), "warmup": warmup, "steps": len(ta)}


def heldout_loss(stage, batches):
    if not batches:
        return None
    v = []
    with torch.no_grad():
        for ids in batches:
            loss, handle = pipe_loss(stage, ids, False, stage[3])
            v.append(bcast_float(float(loss) if loss is not None else None))
            handle.h = handle.loss = handle.h0 = None
    m = sum(v) / len(v)
    return {"batches": len(v), "mean_loss": m, "perplexity": math.exp(m)}


# ----------------------------------------------------------------------------- the row
def one_row(args, B, S):
    seed = 5101 + 31 * B + S
    row = {"model": args.model_dir.name, "B": B, "S": S, "tokens": B * S, "seed": seed, "status": "running",
           "errors": {}, "pipeline": {"world_size": WORLD, "gpus_per_rank": args.gpus, "split_layers": None}}
    dtype = torch.bfloat16
    try:
        ids_all, meta = T.text_tokens(args.model_dir, args.data)
        batches = T.text_batches(ids_all, B, S, args.warmup + args.steps, seed)
        batches2 = T.text_batches(ids_all, B, S, args.warmup + args.steps, seed + 1000) if args.retest else None
        heldout = T.heldout_batches(ids_all, B, S, args.heldout_batches)
        row["data"] = dict(meta, kind="text", holdout_fraction=T.HOLDOUT, window_seed=seed,
                           retest_window_seed=(seed + 1000) if args.retest else None)

        t0 = time.time()
        text, body, keep = load_half(args.model_dir, dtype, args.gpus, args.split)
        stage = (text, body, args.gpus, dtype)
        row["pipeline"]["split_layers"] = args.split
        row["pipeline"]["layers_here"] = len(keep)
        row["model_config"] = {"hidden": int(body.config.hidden_size), "vocab": int(body.config.vocab_size),
                               "layers_total": int(body.config.num_hidden_layers),
                               "parameters_here": sum(p.numel() for p in text.parameters())}
        row["load_seconds"] = round(time.time() - t0, 1)
        if IS_HEAD:
            with torch.no_grad():
                V = int(body.config.vocab_size)
                w = text.lm_head.weight
                z = torch.empty((B * S, V), device=w.device, dtype=dtype).normal_()
                y = torch.randint(0, V, (B * S,), device=w.device)
                with torch.cuda.device(w.device):
                    row["ce_config"] = list(K.tune_ce(z, y) or ())
                del z, y
        torch.cuda.empty_cache()

        # ---- 1. one step from identical weights: FP32 oracle, two PyTorch arms, the candidate
        log("gate: FP32 oracle")
        orc_text, orc_body, _ = load_half(args.model_dir, torch.float32, args.gpus, args.split)
        orc_stage = (orc_text, orc_body, args.gpus, torch.float32)
        l_orc, _, go = arm(orc_stage, batches[0], False, None, None, keep="cuda")
        del orc_text, orc_body, orc_stage; gc.collect(); torch.cuda.empty_cache()
        log("gate: PyTorch and candidate arms")
        l_ref, s_ref, gr = arm(stage, batches[0], False, go, None, keep="cuda")
        l_ref2, s_ref2, _ = arm(stage, batches[0], False, None, gr)
        l_cand, s_cand, _ = arm(stage, batches[0], True, go, gr)
        # second PyTorch arm (two-arm record): the same reference loss with a compiled body, so the gate can
        # compare the candidate's distance from the oracle against the spread between two PyTorch schedules
        l_refc, s_refc = None, None
        try:
            torch._dynamo.reset()
            body_c = torch.compile(body, dynamic=False)
            l_refc, s_refc, _ = arm(stage, batches[0], False, go, gr, body=body_c)
            del body_c
        except Exception as exc:
            row["errors"]["gate_compiled"] = {"error": repr(exc)[:400]}
            log("compiled reference arm failed:", repr(exc)[:200])
        torch._dynamo.reset()
        go = gr = None; gc.collect(); torch.cuda.empty_cache()
        row["heldout"] = {"before": heldout_loss(stage, heldout)}

        S_ref, S_ref2, S_cand = gather_stats(s_ref), gather_stats(s_ref2), gather_stats(s_cand)
        S_refc = gather_stats(s_refc) if s_refc is not None else None
        names = list(S_ref)
        row["one_step"] = {"gate_version": T.GATE_VERSION, "oracle_loss": l_orc,
                           "oracle": T.oracle_gate(names, S_cand, S_ref, S_refc),
                           "compiled_reference_loss": l_refc,
                           "reference_loss": l_ref, "candidate_loss": l_cand,
                           "loss_rel_diff": abs(l_cand - l_ref) / max(abs(l_ref), 1e-30),
                           "reference_rerun_loss_rel_diff": abs(l_ref2 - l_ref) / max(abs(l_ref), 1e-30),
                           "candidate_vs_reference": T.compare(S_cand, S_ref),
                           "reference_rerun_vs_reference": T.compare(S_ref2, S_ref),
                           "thresholds": {"loss_rel": T.LOSS_REL, "grad_factor": T.GRAD_FACTOR,
                                          "grad_floor": T.GRAD_FLOOR, "v1_grad_rel_l2": T.GRAD_REL_L2_V1}}
        c = row["one_step"]["candidate_vs_reference"]
        row["gate"] = {"version": T.GATE_VERSION,
                       "pass": bool(row["one_step"]["loss_rel_diff"] <= T.LOSS_REL and c["missing"] == 0
                                    and row["one_step"]["oracle"]["failing"] == 0),
                       "v1_would_pass": bool(c["max_rel_l2"] <= T.GRAD_REL_L2_V1)}
        ta = row["one_step"]["oracle"].get("two_arm")
        if ta is not None:
            row["gate"]["two_arm_pass"] = bool(row["one_step"]["loss_rel_diff"] <= T.LOSS_REL and c["missing"] == 0
                                               and ta["failing"] == 0)
        if not row["gate"]["pass"]:
            row["gate_reasons"] = ["candidate failed the one-step gate"]
            row["timing_is_diagnostic_only"] = True
        del S_ref, S_ref2, S_cand, S_refc, s_ref, s_ref2, s_cand, s_refc; gc.collect(); torch.cuda.empty_cache()

        # ---- 2. paired step timing (one copy of the weights, as --lean does on one node)
        log("timing: initial")
        opt = T.make_opt(text, args)
        XFER["forward_s"] = XFER["backward_s"] = 0.0; XFER["calls"] = 0
        row["timing"] = {"eager": paired_steps(stage, step_fn(stage, opt, False), step_fn(stage, opt, True),
                                               batches, args.warmup, seed + 1)}
        row["timing"]["eager"]["shared_weights"] = True
        if args.aa:
            row["timing"]["aa"] = paired_steps(stage, step_fn(stage, opt, False), step_fn(stage, opt, False),
                                               batches, args.warmup, seed + 3)
        row["transfer_seconds"] = {k: round(v, 3) for k, v in XFER.items()}
        t = row["timing"]
        row["speedup_vs_fastest"] = min(x["speedup"] for k, x in t.items() if k != "aa")
        row["fastest_reference"], row["speedup_vs_fastest_reference"] = T.verdict(t)
        wins = row["speedup_vs_fastest_reference"] > T.WIN
        if args.retest:
            log("timing: retest")
            row["retest"] = {"eager": paired_steps(stage, step_fn(stage, opt, False), step_fn(stage, opt, True),
                                                   batches2, args.warmup, seed + 1001)}
            row["retest"]["eager"]["shared_weights"] = True
            row["retest_fastest_reference"], row["retest_speedup_vs_fastest_reference"] = T.verdict(row["retest"])
            wins = wins and row["retest_speedup_vs_fastest_reference"] > T.WIN
        del opt; gc.collect(); torch.cuda.empty_cache()

        # ---- 3. loss trajectory and held-out loss: each arm alone from the checkpoint
        log("trajectories")
        traj = {"steps": len(batches)}
        for name, fused in (("reference", False), ("candidate", True), ("reference_rerun", False)):
            if name == "reference_rerun" and not args.aa:
                continue
            del text, body, stage; gc.collect(); torch.cuda.empty_cache()
            text, body, _ = load_half(args.model_dir, dtype, args.gpus, args.split)
            stage = (text, body, args.gpus, dtype)
            run = step_fn(stage, T.make_opt(text, args), fused)
            traj[name + "_losses"] = [bcast_float(run(ids)) for ids in batches]
            if name != "reference_rerun":
                row["heldout"][name + "_after"] = heldout_loss(stage, heldout)
                row["heldout"]["optimizer_steps"] = len(batches)
        diff = lambda a, b: max(abs(x - y) for x, y in zip(traj[a], traj[b]))
        traj["loss_max_abs_diff"] = diff("reference_losses", "candidate_losses")
        if args.aa:
            traj["reference_rerun_loss_max_abs_diff"] = diff("reference_losses", "reference_rerun_losses")
            h = row["heldout"]
            if h.get("reference_after") and h.get("candidate_after"):
                r0 = h["reference_after"]["mean_loss"]
                dc = abs(h["candidate_after"]["mean_loss"] - r0)
                d2 = abs(traj["reference_rerun_loss_max_abs_diff"])
                traj["multi_step"] = {"heldout_abs_diff_candidate": dc, "heldout_abs_diff_reference_rerun": d2,
                                      "heldout_within": bool(dc <= max(T.GRAD_FACTOR * d2, T.LOSS_REL * abs(r0))),
                                      "trajectory_limit": max(T.GRAD_FACTOR * traj["reference_rerun_loss_max_abs_diff"],
                                                              T.LOSS_REL * abs(traj["reference_losses"][0])),
                                      "trajectory_within": bool(traj["loss_max_abs_diff"] <=
                                                                max(T.GRAD_FACTOR * traj["reference_rerun_loss_max_abs_diff"],
                                                                    T.LOSS_REL * abs(traj["reference_losses"][0])))}
        row["trajectory"] = traj
        row["peak_memory_gib_per_gpu"] = [round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in range(args.gpus)]
        row["kept"] = bool(row["gate"]["pass"] and wins)
        if "two_arm_pass" in row["gate"]:
            row["kept_two_arm"] = bool(row["gate"]["two_arm_pass"] and wins)
        row["status"] = "tested_pass" if row["gate"]["pass"] else "tested_invalid"
    except Exception as exc:
        row["status"] = "tested_invalid"; row["gate_reasons"] = [repr(exc)]
        row["errors"]["row"] = {"error": repr(exc), "traceback": traceback.format_exc()[-4000:]}
        log("FAILED:", repr(exc)[:300])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--shapes", default="1x512")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--heldout-batches", type=int, default=8)
    ap.add_argument("--retest", action="store_true")
    ap.add_argument("--aa", action="store_true")
    ap.add_argument("--optimizer", choices=("adamw", "sgd", "muon"), default="adamw")
    ap.add_argument("--muon-lr", type=float, default=2e-4)
    ap.add_argument("--gpus", type=int, default=4, help="GPUs per node")
    ap.add_argument("--split", type=int, required=True, help="decoder layers kept by rank 0")
    ap.add_argument("--cpu-threads", type=int, default=8)
    args = ap.parse_args()
    global IS_HEAD
    IS_HEAD = RANK == 1
    torch.set_num_threads(args.cpu_threads)
    torch._dynamo.config.cache_size_limit = 512
    if args.gpus > torch.cuda.device_count():
        ap.error(f"--gpus {args.gpus} but {torch.cuda.device_count()} are visible")
    dist.init_process_group("gloo", rank=RANK, world_size=WORLD,
                            timeout=__import__("datetime").timedelta(seconds=7200))
    log("process group up;", torch.cuda.device_count(), "GPUs,", torch.cuda.get_device_name(0))
    shapes = [tuple(int(x) for x in s.lower().split("x")) for s in args.shapes.split(",") if s]
    rec = {"schema": "osdi-train-step-ce-pipeline-v1", "script": "train_step_ce_pp.py",
           "scope": "whole-model training step with the fused loss, decoder layers split over two nodes "
                    "(pipeline parallel); the only changed operation is the cross-entropy loss and its gradient",
           "environment": {"host": platform.node(), "gpu": torch.cuda.get_device_name(),
                           "torch": torch.__version__, "cuda": torch.version.cuda, "rank": RANK, "world_size": WORLD},
           "protocol": {"shapes": shapes, "dtype": "bfloat16", "optimizer": {"adamw": "AdamW", "sgd": "SGD", "muon": "Muon"}[args.optimizer], "steps": args.steps,
                        "warmup": args.warmup, "retest": bool(args.retest), "aa": bool(args.aa),
                        "gpus": args.gpus * WORLD, "gpus_per_node": args.gpus, "nodes": WORLD,
                        "pipeline_split_layers": args.split, "lean": True, "compile": True,
                        "step_timer": "wall clock between barriers, all GPUs of both nodes synchronized",
                        "reference_loss": "explicit logits.float() + cross_entropy(ignore_index) because the "
                                          "model halves are run separately; the candidate uses the same logits "
                                          "and the same shifted labels"},
           "model": args.model_dir.name, "rows": [], "status": "running", "publication_eligible": False}
    for (B, S) in shapes:
        log(f"start {B}x{S}")
        row = one_row(args, B, S)
        rec["rows"].append(row)
        if RANK == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        t = row.get("timing", {})
        log(json.dumps({"B": B, "S": S, "status": row["status"], "gate": row.get("gate"),
                        "speedup": {k: round(v["speedup"], 4) for k, v in t.items()},
                        "peak": row.get("peak_memory_gib_per_gpu"), "transfer_s": row.get("transfer_seconds"),
                        "reasons": row.get("gate_reasons")}, default=str)[:900])
    rec["status"] = "tested_pass" if rec["rows"] and all(r["status"] == "tested_pass" for r in rec["rows"]) else "tested_invalid"
    rec["publication_eligible"] = rec["status"] == "tested_pass"
    if RANK == 0:
        args.output.write_text(json.dumps(rec, indent=1, default=str) + "\n")
        log(json.dumps({"output": str(args.output), "status": rec["status"], "rows": len(rec["rows"])}))
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
