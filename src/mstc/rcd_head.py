"""共享轻量关系兼容性 Head；输出为比较任务 logit，不是攻击概率。"""
import torch
from torch import nn


class RelationCompatibilityHead(nn.Module):
    def __init__(self, node_dim, num_relations=10, relation_dim=16, hidden_dim=64):
        super().__init__()
        self.relation_embedding = nn.Embedding(num_relations, relation_dim)
        self.mlp = nn.Sequential(nn.Linear(4 * node_dim + relation_dim, hidden_dim),
                                 nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, h_src, relation, h_dst, mask=None):
        features = torch.cat((h_src, h_dst, h_src * h_dst, (h_src - h_dst).abs(),
                              self.relation_embedding(relation)), dim=-1)
        logits = self.mlp(features).squeeze(-1)
        return logits if mask is None else logits.masked_fill(~mask, 0.)
