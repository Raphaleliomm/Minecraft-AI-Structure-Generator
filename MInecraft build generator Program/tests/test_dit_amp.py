import copy

import torch
import pytest

from model import SharedWeightVoxelTransformer


def test_scaled_chunked_backward_matches_unscaled_gradients():
    torch.manual_seed(13)
    model = SharedWeightVoxelTransformer(
        text_vocab_size=8, block_vocab_size=6, grid_size=(2, 2, 2), d_model=8,
        nhead=2, num_layers=1, dim_feedforward=16, dropout=0,
        window_size=0, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0,
    )
    scaled_model = copy.deepcopy(model)
    optimizer = torch.optim.SGD(scaled_model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    targets = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1]])
    weights = torch.tensor([[2., 1., 3., 1., 2., 1., 2., 1.]])
    prompts = torch.tensor([[1, 2, 3]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model.backward_weighted_loss(targets, weights, chunk_voxels=3,
                                            grad_scale=0.5, prompt_ids=prompts)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scaled_loss = scaled_model.backward_weighted_loss(
            targets, weights, chunk_voxels=3, grad_scale=0.5,
            prompt_ids=prompts, scaler=scaler)
    scaler.unscale_(optimizer)
    assert loss == scaled_loss
    for (name, parameter), (_, scaled_parameter) in zip(
            model.named_parameters(), scaled_model.named_parameters()):
        assert (parameter.grad is None) == (scaled_parameter.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, scaled_parameter.grad, rtol=0.01, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_float16_scaled_backward_and_optimizer_step():
    from app.grad_accum import apply_optimizer_step

    model = SharedWeightVoxelTransformer(
        text_vocab_size=8, block_vocab_size=6, grid_size=(2, 2, 2), d_model=8,
        nhead=2, num_layers=1, dim_feedforward=16, dropout=0,
        window_size=0, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    target = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1]], device="cuda")
    prompt = torch.tensor([[1, 2, 3]], device="cuda")
    original = model.output[-1].weight.detach().clone()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model.backward_weighted_loss(target, torch.ones_like(target),
                                            chunk_voxels=3, prompt_ids=prompt, scaler=scaler)
    apply_optimizer_step(model, optimizer, scaler=scaler)
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(original, model.output[-1].weight)


def test_optimizer_rejects_nonfinite_gradients_without_amp():
    from app.grad_accum import apply_optimizer_step
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    before = model.weight.detach().clone()
    model.weight.grad = torch.full_like(model.weight, float('nan'))
    with pytest.raises(RuntimeError, match="non-finite"):
        apply_optimizer_step(model, optimizer)
    torch.testing.assert_close(model.weight, before)
