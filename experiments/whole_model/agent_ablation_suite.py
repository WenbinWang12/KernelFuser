#!/usr/bin/env python3
"""Matched controller ablation on one A800 decode shape.

All three arms use the same checkpoint, shape, CUDA harness, correctness gate,
timing budget and tile budget.  ``model-only`` is a one-shot fixed fused plan,
``harness-only`` sends the fixed unfused path through the same immutable harness,
and ``full-controller`` enables the coordinate search and shape back-off used by
the main decode runner.  The runner does not invoke an LLM, so language-model
tokens remain null and this receipt is an ablation of controller/harness behavior,
not a claim of a true LLM episode.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time


MODES = ("model-only", "harness-only", "full-controller")


def load_json(path: Path):
    text = path.read_text(encoding="utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    return json.loads(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--runner", type=Path, default=Path(__file__).with_name("e2e_decode2.py"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--shapes", default="1x256")
    ap.add_argument("--tune-layers", type=int, default=4)
    ap.add_argument("--rounds-initial", type=int, default=2)
    ap.add_argument("--rounds-retest", type=int, default=3)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--autotune", action="store_true")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = args.output.parent / (args.output.stem + "_runs")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    t0 = time.monotonic()
    runs = {}
    for mode in MODES:
        out = run_dir / f"{mode}.json"
        cmd = [sys.executable, str(args.runner), "--model-dir", str(args.model_dir),
               "--shapes", args.shapes, "--tune-layers", str(args.tune_layers),
               "--rounds-initial", str(args.rounds_initial),
               "--rounds-retest", str(args.rounds_retest), "--samples", str(args.samples),
               "--ablation-mode", mode, "--output", str(out)]
        if args.autotune:
            cmd.append("--autotune")
        log = run_dir / f"{mode}.log"
        with log.open("w", encoding="utf-8") as stream:
            rc = subprocess.run(cmd, check=False, stdout=stream, stderr=subprocess.STDOUT,
                                env=os.environ.copy()).returncode
        runs[mode] = {"returncode": rc, "receipt": str(out), "log": str(log)}
        if rc != 0:
            break
    measurements = {}
    for mode, item in runs.items():
        p = Path(item["receipt"])
        if not p.exists():
            continue
        rec = load_json(p)
        rows = rec.get("rows", [])
        row = rows[0] if rows else {}
        ctrl = row.get("controller", {})
        measurements[mode] = {
            "status": rec.get("status"),
            "row_status": row.get("status"),
            "gate": row.get("gate", {}).get("pass"),
            "kept": row.get("kept"),
            "speedup_vs_fastest": row.get("speedup_vs_fastest"),
            "fastest_baseline": row.get("fastest_baseline"),
            "seconds": row.get("seconds"),
            "controller": ctrl,
        }
    finished = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    statuses = [m.get("status") for m in measurements.values()]
    complete = len(measurements) == len(MODES)
    receipt = {
        "schema": "fusionagent-a800-matched-ablation-v1",
        "status": "tested_pass" if complete and all(s == "tested_pass" for s in statuses) else "tested_invalid",
        "scope": "matched controller/harness ablation; no LLM invocation",
        "protocol": {
            "model_dir": str(args.model_dir), "shapes": args.shapes, "modes": list(MODES),
            "dtype": "bfloat16", "tune_layers": args.tune_layers,
            "rounds_initial": args.rounds_initial, "rounds_retest": args.rounds_retest,
            "samples": args.samples, "autotune": args.autotune,
            "same_model_templates_harness_budget": True,
        },
        "started_utc": started, "finished_utc": finished,
        "wall_seconds": time.monotonic() - t0,
        "runs": runs, "measurements": measurements,
        "provenance": {
            "controller": "agent_ablation_suite.py",
            "language_model": None,
            "episode_type": "deterministic-matched-controller-ablation",
            "note": "This receipt separates one-shot policy, immutable harness, and scripted full controller. It is not an LLM episode trace.",
        },
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "output": str(args.output),
                      "wall_seconds": round(receipt["wall_seconds"], 1),
                      "modes": list(measurements)}), flush=True)
    return 0 if receipt["status"] == "tested_pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
