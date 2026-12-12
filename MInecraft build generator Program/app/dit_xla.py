"""Fixed-shape DiT loss for XLA accelerators."""
from __future__ import annotations
import torch
from torch.nn import functional as F


def backward_xla_loss(model, targets, weights, *, prompt_embeddings, prompt_attention_mask,
                      diffusion_mask, diffusion_time, chunk_voxels=512, grad_scale=1.0):
    """Backward with static-size output chunks; return an unscaled loss tensor."""
    batch = targets.shape[0]
    targets = model.safe_clamp_target(targets.reshape(batch, model.num_voxels))
    weights = weights.reshape_as(targets)
    mask = diffusion_mask.to(device=targets.device, dtype=torch.bool).reshape_as(targets)
    time = diffusion_time.to(device=targets.device, dtype=torch.float32).reshape(batch)
    decoded = model.decoded(None, prompt_embeddings, prompt_attention_mask,
                            targets.masked_fill(mask, model.start_token_id), time)
    weights = weights * mask
    denominator = weights.sum().clamp_min(1.0)
    if model.training and model.voxel_mask_ratio > 0:
        keep = torch.rand_like(weights) >= model.voxel_mask_ratio
        weights = torch.where(targets.eq(0), weights * keep / (1.0 - model.voxel_mask_ratio), weights)
    params = tuple(p for p in model.output.parameters() if p.requires_grad)
    feature_grads = []
    loss_total = torch.zeros((), dtype=torch.float32, device=decoded.device)
    for start in range(0, model.num_voxels, chunk_voxels):
        end = min(start + chunk_voxels, model.num_voxels)
        features = decoded[:, start:end, :]
        logits = model.output(features)
        loss = (F.cross_entropy(logits.reshape(-1, model.block_vocab_size),
                                targets[:, start:end].reshape(-1), reduction='none')
                * weights[:, start:end].reshape(-1)).sum() / denominator
        grads = torch.autograd.grad(loss * grad_scale, (features, *params), allow_unused=True)
        feature_grads.append(grads[0])
        for param, grad in zip(params, grads[1:]):
            if grad is not None:
                param.grad = grad if param.grad is None else param.grad + grad
        loss_total = loss_total + loss.detach()
    decoded.backward(torch.cat(feature_grads, dim=1))
    return loss_total
