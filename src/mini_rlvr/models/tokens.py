import torch
import torch.nn.functional as F


def response_mask(generated_ids, eos_ids):
    """Include the first EOS action, exclude every subsequent padding position."""
    eos = torch.isin(generated_ids, generated_ids.new_tensor(eos_ids))
    return eos.long().cumsum(dim=1) - eos.long() == 0


def token_logprobs(prediction_logits, target_ids):
    """Inputs are aligned by the caller: logit at t predicts id at t+1."""
    flat = prediction_logits.float().reshape(-1, prediction_logits.size(-1))
    return -F.cross_entropy(flat, target_ids.reshape(-1), reduction="none").view_as(target_ids)
