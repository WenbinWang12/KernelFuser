#!/usr/bin/env python3
"""CPU check of the functional decode code of e2e_decode2.py against transformers, on small random checkpoints.

It needs no GPU, no Triton and no downloaded weights: for each family a randomly initialized model with a small
configuration is saved with save_pretrained, loaded with e2e_decode2.Decoder, and the next-token logits of
  (a) step_vendor (one decode step over the key/value cache) and
  (b) forward_full (wide: the FP32 oracle path)
are compared with the logits of the transformers model.  Norm weights are randomized so that a wrong gain
convention shows.  The Gemma-3 configurations use a window shorter than the cache, so the sliding layers, their
local RoPE table and the windowed cache slice are exercised.

It does NOT check the Triton kernels or any timing; those need a GPU (e2e_decode2.py without --cpu-check).

    python tests/check_decode_functional.py            # prints one JSON line per case, exits 1 on a failure
"""
import json, sys, tempfile, types
from pathlib import Path

import torch
import transformers  # noqa: F401  (must be imported before the Triton stand-in below: it probes for the real package)
from transformers import (Gemma3Config, Gemma3ForCausalLM, Gemma3ForConditionalGeneration, Gemma3TextConfig,
                          LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM)

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

# e2e_decode2 and the modules it imports use Triton decorators at import time; give them a stand-in if Triton is absent
try:
    import triton  # noqa: F401
except Exception:
    t = types.ModuleType("triton"); tl = types.ModuleType("triton.language")
    t.jit = lambda f: f
    t.cdiv = lambda a, b: -(-a // b)
    t.__version__ = "absent"
    tl.constexpr = int
    t.language = tl
    sys.modules["triton"], sys.modules["triton.language"] = t, tl

import e2e_decode2 as E  # noqa: E402

TOL = 2e-4


def randomize_norms(model, std):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 1 and "norm" in n:
                p.add_(torch.randn_like(p) * std)


def case(name, build, T, B=2):
    torch.manual_seed(1234)
    model = build().eval()
    randomize_norms(model, 0.2)
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d, safe_serialization=True)
        m = E.Decoder(Path(d), "cpu", torch.float32)
    ids = torch.randint(0, m.vocab, (B, T + 1))
    with torch.no_grad():
        theirs = model(input_ids=ids, use_cache=False).logits[:, -1]
        _, cK, cV = E.forward_full(m, ids[:, :T], False, T + 1)
        cosT, sinT = E.step_tables(m, T, "cpu")
        step = E.step_vendor(m, ids[:, T].contiguous(), cK, cV, cosT, sinT, T)
        full = torch.nn.functional.linear(E.forward_full(m, ids, True)[0][:, -1], m.lm_head)
    rel = lambda a: float((a - theirs).norm() / theirs.norm())
    out = {"case": name, "model_type": m.model_type, "family": m.family, "layers": m.n_layers, "T": T,
           "sliding_window": m.window, "sliding_layers": sum(m.sliding),
           "layers_with_clipped_window": sum(1 for i in range(m.n_layers) if m.t0(i, T) > 0),
           "step_vs_hf_relative_l2": rel(step), "full_vs_hf_relative_l2": rel(full),
           "top1_agreement": float((step.argmax(-1) == theirs.argmax(-1)).float().mean())}
    out["pass"] = out["step_vs_hf_relative_l2"] < TOL and out["full_vs_hf_relative_l2"] < TOL
    print(json.dumps(out), flush=True)
    return out["pass"]


def main():
    small = dict(vocab_size=320, hidden_size=64, intermediate_size=160, num_hidden_layers=7, num_attention_heads=4,
                 num_key_value_heads=2)
    gem = dict(small, head_dim=16, query_pre_attn_scalar=24, sliding_window=8, max_position_embeddings=128)
    ok = True
    # regression: the unchanged Llama path still agrees
    ok &= case("llama", lambda: LlamaForCausalLM(LlamaConfig(**small, max_position_embeddings=128)), T=24)
    ok &= case("mistral", lambda: MistralForCausalLM(MistralConfig(**small, max_position_embeddings=128, sliding_window=None)), T=24)
    # Gemma-3 text model: window (8) shorter than the cache (24): sliding layers see only the last 8 positions
    ok &= case("gemma3_text, window < cache", lambda: Gemma3ForCausalLM(Gemma3TextConfig(**gem)), T=24)
    # window longer than the cache: no clipping, checks the two RoPE tables alone
    ok &= case("gemma3_text, window > cache", lambda: Gemma3ForCausalLM(Gemma3TextConfig(**dict(gem, sliding_window=64))), T=24)
    # linear RoPE scaling of the global table only (the released checkpoints from 4B up declare factor 8)
    ok &= case("gemma3_text, linear rope scaling", lambda: Gemma3ForCausalLM(Gemma3TextConfig(**dict(gem, rope_scaling={"rope_type": "linear", "factor": 8.0}))), T=24)
    # multimodal checkpoint layout (text_config nested, weights under another prefix, vision tower with biases)
    def multimodal():
        vis = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14)
        return Gemma3ForConditionalGeneration(Gemma3Config(text_config=gem, vision_config=vis, mm_tokens_per_image=4))
    ok &= case("gemma3 (multimodal layout)", multimodal, T=24)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
