"""稳定的 masked InfoNCE 与相对候选关系异常分数。"""
import math
import torch


def relation_score(positive, negative, mask, temperature=0.2):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature 必须有限且为正数")
    if negative.shape != mask.shape or positive.shape != negative.shape[:-1]:
        raise ValueError("正负 logit 与 mask 形状不匹配")
    # 在 float64 中做差，避免极端 float32 logits 的减法/除法溢出。
    pos = positive.double()
    delta = (negative.double() - pos.unsqueeze(-1)) / temperature
    delta = delta.masked_fill(~mask, -torch.inf)
    values = torch.logsumexp(torch.cat((torch.zeros_like(pos).unsqueeze(-1), delta), -1), -1)
    return values, mask.any(-1)


def contrastive_loss(positive, negative, mask, temperature=0.2):
    values, valid = relation_score(positive, negative, mask, temperature)
    # 全无有效候选时仍保持安全的可微零值。
    loss = values.sum() / valid.sum().clamp_min(1)
    return loss, values, valid
