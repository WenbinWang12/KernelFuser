"""CPU check of moe_route.py against the transformers MoE block (no GPU, no Triton, no checkpoint).
  python tests/test_moe_route.py        (from experiments/whole_model)
A small randomly initialized Qwen3Moe decoder; the routing-resolved block must equal the transformers block."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import moe_route as R  # noqa: E402

import transformers  # noqa: E402
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

torch.manual_seed(0)
cfg = Qwen3MoeConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, moe_intermediate_size=48, num_experts=12, num_experts_per_tok=4,
                     norm_topk_prob=True, decoder_sparse_step=1, max_position_embeddings=128)
m = Qwen3MoeForCausalLM(cfg).eval()
for p in m.parameters():                       # default init is tiny; make routing and experts non-trivial
    torch.nn.init.normal_(p, std=0.3)
worst = 0.0
with torch.no_grad():
    for li, layer in enumerate(m.model.layers):
        lay = R.Layout(layer.mlp)
        assert (lay.E, lay.I, lay.k, lay.norm_topk, lay.shared) == (12, 48, 4, True, False), vars(lay)
        for B in (1, 4, 16):
            n = torch.randn(B, 64)
            ref = layer.mlp(n[None])
            ref = (ref[0] if isinstance(ref, tuple) else ref)[0]
            idx = R.topk(n, lay)
            groups = R.resolve(idx)
            assert sorted(e for e, *_ in groups) == [e for e, *_ in groups]
            assert sum(len(t) for _, t, _, _ in groups) == B * lay.k
            out = R.eager_block(lay, n, idx, groups)
            err = float((out - ref).abs().max() / ref.abs().max())
            worst = max(worst, err)
            print(f"layer {li} B={B:2d} experts hit {len(groups):2d}  max rel diff {err:.2e}")
            # a second, different input with the OLD groups must differ from its own reference (the groups are data)
            n2 = torch.randn(B, 64)
            ref2 = layer.mlp(n2[None]); ref2 = (ref2[0] if isinstance(ref2, tuple) else ref2)[0]
            stale = R.eager_block(lay, n2, idx, groups)
            assert float((stale - ref2).abs().max()) > 1e-3, "stale routing unexpectedly matched"
assert worst < 1e-5, worst
print("transformers", transformers.__version__, "torch", torch.__version__, "OK, worst", worst)
