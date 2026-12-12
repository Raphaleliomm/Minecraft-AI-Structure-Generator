"""Bounded SSA forward values must not conceal an explosive backward path."""
import copy

import torch

from model import LocalWindowDecoderLayer


def test_old_ssa_gradient_explodes_but_fixed_context_preserves_residual_gradient():
    layer = LocalWindowDecoderLayer(4, 2, 8, 0, 2, tread_ratio=0, ssa_topk=2)
    meta = (1, 4, 2, 2, 4, 2, 1, 1, 2, (0, 0, 0))
    results = {}
    for detach in (False, True):
        layer.ssa_detach_context = detach
        source = torch.ones(2, 8, 4, requires_grad=True)
        output = source
        for _ in range(14):
            output = layer._spatial_sparse_attention(output, meta)
        # Both versions have completely innocuous forward activations.
        torch.testing.assert_close(output, source)
        output[..., 0].sum().backward()
        results[detach] = source.grad
    assert results[False].abs().max() > 1e18
    expected = torch.zeros(2, 8, 4)
    expected[..., 0] = 1
    torch.testing.assert_close(results[True], expected)


def test_ssa_fix_preserves_forward_values_and_local_attention_gradients():
    torch.manual_seed(41)
    layer = LocalWindowDecoderLayer(8, 2, 16, 0, 2, tread_ratio=0, ssa_topk=2)
    old = copy.deepcopy(layer)
    old.ssa_detach_context = False
    target = torch.randn(1, 64, 8, requires_grad=True)
    memory = torch.randn(1, 3, 8, requires_grad=True)
    current = layer(target, memory, (4, 4, 4), shifted=True)
    previous = old(target, memory, (4, 4, 4), shifted=True)
    torch.testing.assert_close(current, previous, rtol=0, atol=0)
    current.square().mean().backward()
    for parameter in (layer.self_attn.in_proj_weight, layer.multihead_attn.in_proj_weight,
                      layer.linear1.weight, layer.linear2.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert torch.isfinite(target.grad).all() and torch.isfinite(memory.grad).all()
