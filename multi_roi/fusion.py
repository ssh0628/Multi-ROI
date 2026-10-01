"""Decision fusion on cached logits with shape [..., views, classes]."""

import torch
import torch.nn.functional as F

FUSION_METHODS = ("logit_average", "probability_average", "majority_vote")


def fuse_logits(logits: torch.Tensor, method: str = "logit_average") -> torch.Tensor:
    """Return class scores; majority-vote scores are vote fractions.

    Logit/probability fusion returns probabilities. Majority-vote ties use
    probability average, then the smallest class index for an exact tie.
    """
    if logits.ndim < 2 or logits.shape[-2] == 0 or logits.shape[-1] < 2:
        raise ValueError("logits must have shape [..., views, classes] with nonempty views")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must be finite")
    logits = logits.float()
    if method == "logit_average":
        return logits.mean(dim=-2).softmax(dim=-1)
    if method == "probability_average":
        return logits.softmax(dim=-1).mean(dim=-2)
    if method == "majority_vote":
        votes = F.one_hot(logits.argmax(dim=-1), logits.shape[-1]).float().mean(dim=-2)
        return votes
    raise ValueError(f"Unknown fusion method: {method}")


def predict_class(logits: torch.Tensor, method: str = "logit_average") -> torch.Tensor:
    scores = fuse_logits(logits, method)
    if method != "majority_vote":
        return scores.argmax(dim=-1)
    tied = scores == scores.max(dim=-1, keepdim=True).values
    probability_mean = logits.float().softmax(dim=-1).mean(dim=-2)
    return probability_mean.masked_fill(~tied, -1.0).argmax(dim=-1)
