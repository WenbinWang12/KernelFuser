"""Routing-resolved mixture-of-experts block in plain PyTorch (no Triton), written 2026-12-06.

The transformers MoE blocks (Qwen3MoeSparseMoeBlock, Qwen3_5MoeSparseMoeBlock) find the experts that were hit with
nonzero() and torch.where(), a host readback with data-dependent shapes, so they cannot be captured in a CUDA
graph.  For a FIXED input the expert set of every token is fixed.  resolve() turns the top-k indices of that input
into per-expert token groups once, outside any capture; eager_block() then runs the same arithmetic as the
transformers loop (same expert order, same accumulation with index_add_) with static shapes only.

Two weight layouts are read, always from the module at call time (the FP32 oracle of the decode harness replaces
the parameter tensors, so no reference is kept):
  list      transformers 4.5x Qwen3Moe: experts = ModuleList of MLPs with gate_proj / up_proj / down_proj
  stacked   transformers 5.x: experts.gate_up_proj [E, 2I, H] (gate rows first) and experts.down_proj [E, H, I]
"""
import torch
import torch.nn.functional as F


class Layout:
    def __init__(self, mlp):
        self.mlp = mlp
        ex = mlp.experts
        self.stacked = hasattr(ex, "gate_up_proj")
        if self.stacked:
            self.E, self.I = int(ex.gate_up_proj.shape[0]), int(ex.gate_up_proj.shape[1]) // 2
        else:
            self.E, self.I = len(ex), int(ex[0].gate_proj.weight.shape[0])
        self.k = int(getattr(mlp, "top_k", None) or mlp.gate.top_k)
        self.norm_topk = bool(getattr(mlp, "norm_topk_prob", getattr(mlp.gate, "norm_topk_prob", True)))
        self.shared = getattr(mlp, "shared_expert", None) is not None

    def router(self):
        return self.mlp.gate.weight.detach()

    def gate_up_cat(self, e):                     # stacked layout only: [2I, H], gate rows first
        return self.mlp.experts.gate_up_proj[e].detach()

    def gate_up(self, e):                         # two contiguous [I, H] matrices
        if self.stacked:
            w = self.mlp.experts.gate_up_proj.detach()
            return w[e, :self.I], w[e, self.I:]
        x = self.mlp.experts[e]
        return x.gate_proj.weight.detach(), x.up_proj.weight.detach()

    def down(self, e):                            # [H, I]
        if self.stacked:
            return self.mlp.experts.down_proj[e].detach()
        return self.mlp.experts[e].down_proj.weight.detach()

    def shared_weights(self):                     # gate [1, H]; gate_proj, up_proj [Is, H]; down_proj [H, Is]
        s = self.mlp.shared_expert
        return (self.mlp.shared_expert_gate.weight.detach(), s.gate_proj.weight.detach(), s.up_proj.weight.detach(),
                s.down_proj.weight.detach())


def probs(n, router):
    return F.softmax(F.linear(n, router), dim=-1, dtype=torch.float)


def topk(n, lay):
    """Expert indices [B, k] of the normalized hidden state n, as the transformers router selects them."""
    return torch.topk(probs(n, lay.router()), lay.k, dim=-1).indices


def resolve(idx):
    """idx [B, k] -> [(expert, token rows, flat positions token*k+slot, all_tokens_in_order)], experts ascending and
    rows in the order of torch.where over the [k, tokens] mask, as in the transformers loop.  Reads idx on the host."""
    B, k = idx.shape
    rows = idx.detach().cpu().tolist()
    by = {}
    for slot in range(k):
        for tok in range(B):
            by.setdefault(rows[tok][slot], []).append((tok, slot))
    groups = []
    for e in sorted(by):
        tok = [t for t, _ in by[e]]
        groups.append((e, torch.tensor(tok, device=idx.device, dtype=torch.long),
                       torch.tensor([t * k + s for t, s in by[e]], device=idx.device, dtype=torch.long),
                       tok == list(range(B))))
    return groups


def weights(n, lay, idx):
    """Routing weights of the resolved experts, flattened to [B*k]: softmax over all experts in FP32, the entries of
    the resolved experts, renormalized, cast to the hidden dtype (the values the transformers router returns)."""
    v = probs(n, lay.router()).gather(1, idx)
    if lay.norm_topk:
        v = v / v.sum(dim=-1, keepdim=True)
    return v.to(n.dtype).reshape(-1)


def eager_block(lay, n, idx, groups, act=F.silu):
    """Output of the MoE block for the normalized hidden state n [B, H], without the residual."""
    w = weights(n, lay, idx)
    acc = torch.zeros_like(n)
    for e, tok, flat, full in groups:
        cur = n if full else n.index_select(0, tok)
        if lay.stacked:
            gate, up = F.linear(cur, lay.gate_up_cat(e)).chunk(2, dim=-1)
        else:
            wg, wu = lay.gate_up(e)
            gate, up = F.linear(cur, wg), F.linear(cur, wu)
        out = F.linear(act(gate) * up, lay.down(e))
        acc.index_add_(0, tok, (out * w.index_select(0, flat)[:, None]).to(acc.dtype))
    if lay.shared:
        sg, wg, wu, wd = lay.shared_weights()
        acc = acc + torch.sigmoid(F.linear(n, sg)) * F.linear(act(F.linear(n, wg)) * F.linear(n, wu), wd)
    return acc
