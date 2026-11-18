"""Causal prefix Top-k and the raw NTA score shared by training and inference."""

import torch
from torch import nn
from torch.nn import functional as F


def aligned_event_score(type_ce, positive, negative, mask, warm, temperature, weight):
    """Add bounded pairwise excess; unavailable relations reduce to Type CE."""
    finite_positive = torch.isfinite(positive)
    valid = mask & warm[:, None] & finite_positive[:, None] & torch.isfinite(negative)
    safe_positive = torch.where(finite_positive, positive, 0.)
    safe_negative = torch.where(valid, negative, safe_positive[:, None])
    excess = (2. * torch.sigmoid((safe_negative - safe_positive[:, None]) / temperature) - 1.).relu()
    count = valid.sum(-1)
    evidence = excess.sum(-1) / count.clamp_min(1)
    return type_ce + weight * evidence, evidence, count


class CausalNodeTail(nn.Module):
    """Keep detached Top-k values and counts for TRAIN, reset each epoch."""

    def __init__(self, num_nodes, batch_size, topk, margin, softness):
        super().__init__()
        self.num_nodes = num_nodes
        self.batch_size = batch_size
        self.topk = topk
        self.margin = margin
        self.softness = softness
        self.register_buffer("counts", None, persistent=False)
        self.register_buffer("tops", None, persistent=False)

    def reset_state(self):
        if self.counts is not None:
            self.counts.zero_()
            self.tops.fill_(-torch.inf)

    def forward(self, scores, endpoints):
        if scores.numel() == 0:
            empty = scores.detach()
            return scores.sum(), dict(nodes=endpoints.flatten(), prior=empty, count=empty,
                                      weight=empty, top=empty)
        if self.counts is None:
            self.counts = endpoints.new_zeros(self.num_nodes)
            self.tops = scores.new_full((self.num_nodes, self.topk), -torch.inf)

        # One incidence per endpoint (a self-loop contributes twice).
        nodes, groups, counts = torch.unique(
            endpoints.T.reshape(-1), sorted=True, return_inverse=True, return_counts=True
        )
        old_counts = self.counts[nodes]
        new_counts = old_counts + counts
        values = torch.cat((self.tops[nodes].flatten(), scores.repeat_interleave(2)))
        old_groups = torch.arange(nodes.numel(), device=nodes.device).repeat_interleave(self.topk)
        group = torch.cat((old_groups, groups))
        # Stable ties prefer earlier prefix entries, then current event order.
        by_value = values.detach().argsort(descending=True, stable=True)
        by_group = by_value[group[by_value].argsort(stable=True)]
        starts = (counts + self.topk).cumsum(0) - (counts + self.topk)
        selected = values[by_group[starts[:, None] + torch.arange(self.topk, device=nodes.device)]]
        top = selected.masked_fill(torch.isneginf(selected), 0.).sum(-1) / new_counts.clamp_max(self.topk)
        # f(c+b)-f(c) for f(c)=c/(1+c); stable even at large c.
        weight = counts.to(scores.dtype) / ((old_counts.to(scores.dtype) + 1.) * (new_counts.to(scores.dtype) + 1.))
        loss = (weight * self.softness * F.softplus((top - self.margin) / self.softness)).sum()
        # A fixed denominator preserves the per-node epoch bound at short window tails.
        loss = loss / self.batch_size
        with torch.no_grad():
            self.counts[nodes] = new_counts
            self.tops[nodes] = selected
        return loss, dict(nodes=nodes, prior=old_counts, count=new_counts,
                          weight=weight, top=top.detach())
