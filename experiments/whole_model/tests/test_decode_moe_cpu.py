"""CPU check of the glue of e2e_decode_moe.py (no GPU, no Triton, no checkpoint).
  python tests/test_decode_moe_cpu.py        (from experiments/whole_model)
Small randomly initialized MoE decoders in FP32.  The two Triton kernels are replaced by their PyTorch definitions,
so this checks everything around them: the cached single-token step against the transformers cached step, the
routing resolution, and the per-expert unfused / candidate assembly (expert order, weights, accumulation, shared
expert, norm gain).  With transformers 5.x it also covers the stacked expert layout and the Qwen3.5 MoE decoder."""
import copy
import os
import sys
from pathlib import Path

if os.environ.get("KF_NO_FLA"):     # the fla kernels of the Qwen3.5 linear attention are Triton (GPU only):
    sys.modules["fla"] = None       # hide the package so that transformers takes its PyTorch definition

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import e2e_decode_moe as M  # noqa: E402
import transformers  # noqa: E402


class FakeDM:
    """decode_mlp.gate_up / down as PyTorch expressions (norm prologue never used by e2e_decode_moe.py)."""
    DEFAULT = (64, 128, 4, 3)

    @staticmethod
    def gate_up(x, g32, Wg, Wu, cfg, fused, gelu, eps, norm=None):
        assert not (fused if norm is None else norm) and not gelu
        assert Wg.is_contiguous() and Wu.is_contiguous() and x.is_contiguous()
        a, b = F.linear(x, Wg), F.linear(x, Wu)
        return (F.silu(a) * b, None) if fused else (a, b)

    @staticmethod
    def down(h, Wd, x, cfg, res):
        assert Wd.is_contiguous() and h.is_contiguous()
        o = F.linear(h, Wd)
        if res:
            assert x.shape == o.shape
            o = o + x
        return o


def tiny_models():
    out = []
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    cfg = Qwen3MoeConfig(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, moe_intermediate_size=48, num_experts=12, num_experts_per_tok=4,
                         norm_topk_prob=True, decoder_sparse_step=1, max_position_embeddings=128)
    out.append(("qwen3_moe", Qwen3MoeForCausalLM(cfg)))
    try:
        from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig
    except ImportError:
        print("no Qwen3.5 MoE classes in transformers", transformers.__version__, "- skipped")
        return out
    cfg = Qwen3_5MoeTextConfig(vocab_size=300, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                               num_key_value_heads=2, head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=40,
                               num_experts=10, num_experts_per_tok=3, max_position_embeddings=128,
                               linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
                               linear_num_key_heads=4, linear_num_value_heads=4)
    out.append(("qwen3_5_moe", Qwen3_5MoeForCausalLM(cfg)))
    return out


def rel(a, b):
    return float((a - b).norm() / b.norm())


torch.manual_seed(0)
cfgk = {"gate_up": FakeDM.DEFAULT, "down": FakeDM.DEFAULT}
for name, m in tiny_models():
    m = m.eval()
    for pname, p in m.named_parameters():          # default init is tiny or zero; make every site non-trivial
        torch.nn.init.normal_(p, std=0.05 if p.dim() == 1 else 0.3)
    text = m.model
    types = [M.block_type(layer) for layer in text.layers]
    with torch.no_grad():
        bl = M.MoeBlocks(text, FakeDM, comp=lambda fn: fn)
        print(name, "layout", "stacked" if bl.lay[0].stacked else "list", "shared", bl.lay[0].shared, "gain", bl.gain_kind,
              "layers", types, "experts impl", getattr(text.config, "_experts_implementation", None))
        for B, T in ((1, 9), (4, 7), (16, 5)):
            ids = torch.randint(0, 300, (B, T + 1))
            new = ids[:, T].contiguous()
            cache, pkv, _last = M.prefill_state(text, ids, T)
            h1 = text.embed_tokens(new)[:, None, :]
            pos = M.positions(text, h1, B, T)
            tf_step = M.make_step(m, text, cache, pos, None)
            routes, info = M.resolve_routes(text, bl, tf_step, new)
            bl.set_routes(routes)
            ref = m.lm_head(text(input_ids=new[:, None], past_key_values=copy.deepcopy(pkv), use_cache=True).last_hidden_state)[:, 0]
            full = m.lm_head(text(input_ids=ids, use_cache=False).last_hidden_state)[:, -1]      # no cache at all
            z = {"transformers": tf_step(new), "again": tf_step(new),
                 "resolved": M.make_step(m, text, cache, pos, bl.resolved)(new),
                 "resolved_piecewise": M.make_step(m, text, cache, pos, bl.resolved, wrap=lambda fn: fn)(new),
                 "unfused": M.make_step(m, text, cache, pos, lambda i, layer, x: bl.unfused(i, x, cfgk))(new),
                 "candidate": M.make_step(m, text, cache, pos, lambda i, layer, x: bl.candidate(i, x, cfgk))(new)}
            err = {k: rel(v, ref) for k, v in z.items()}
            print(f"  B={B:2d} T={T} hit {info['experts_hit_per_layer']} every-row groups {info['groups_serving_every_row']}"
                  f" topk==router {info['topk_equals_transformers_router']} block {info['resolved_block_vs_transformers_block_relative_l2_max']:.1e}"
                  f" cached-vs-full {rel(ref, full):.1e} | " + " ".join(f"{k} {v:.1e}" for k, v in err.items()))
            assert rel(ref, full) < 1e-4, "the transformers cached step itself differs from the full forward"
            assert float((z["transformers"] - z["again"]).abs().max()) == 0.0, "step is not idempotent"
            assert all(v < 1e-4 for v in err.values()), err
            assert info["topk_equals_transformers_router"] in (True, None)
            # stale routing must be visible: the routes of this input on another input do not reproduce it
            other = torch.randint(0, 300, (B,))
            if not bool((other == new).all()):
                ref2 = m.lm_head(text(input_ids=other[:, None], past_key_values=copy.deepcopy(pkv), use_cache=True).last_hidden_state)[:, 0]
                stale = M.make_step(m, text, cache, pos, lambda i, layer, x: bl.candidate(i, x, cfgk))(other)
                assert rel(stale, ref2) > 1e-3, "stale routing unexpectedly matched"
print("transformers", transformers.__version__, "torch", torch.__version__, "OK")
