import torch
import pytest
from model import VoxelTransformer


def make_model():
    return VoxelTransformer(12, 6, grid_size=(2, 2, 2), d_model=8, nhead=2,
        num_layers=1, dim_feedforward=16, dropout=0, recurrent_depth=2,
        window_size=2, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0,
        diffusion_steps=4)


def test_diffusion_trains_on_masked_input_and_time():
    model = make_model().train()
    target = torch.randint(0, 6, (2, 8))
    observed = []
    handle = model.block_embedding.register_forward_pre_hook(lambda module, inputs: observed.append(inputs[0].clone()))
    loss = model.backward_weighted_loss(target, torch.ones_like(target, dtype=torch.float),
                                        chunk_voxels=4, prompt_ids=torch.ones((2, 2), dtype=torch.long))
    handle.remove()
    assert torch.isfinite(torch.tensor(loss)) and loss > 0
    assert observed[0].eq(model.start_token_id).any()
    assert model.time_embedding[0].weight.grad is not None
    assert torch.isfinite(model.time_embedding[0].weight.grad).all()


def test_diffusion_sampling_is_iterative_and_removes_masks():
    model = make_model().eval()
    times = []
    handle = model.time_embedding.register_forward_pre_hook(lambda module, inputs: times.append(inputs[0].clone()))
    output = model.generate(torch.ones((1, 2), dtype=torch.long), num_steps=3, temperature=0, chunk_voxels=4)
    handle.remove()
    assert output.shape == (1, 2, 2, 2)
    assert output.min() >= 0 and output.max() < model.block_vocab_size
    assert len(times) == 3
    assert [round(t.item(), 3) for t in times] == [1.0, 0.667, 0.333]


def test_nonrecurrent_diffusion_updates_independent_layers_and_roundtrips(tmp_path, monkeypatch):
    from app import model_manager
    from app.model_manager import ModelRegistry
    model = VoxelTransformer(12, 6, grid_size=(2, 2, 2), d_model=8, nhead=2,
        num_layers=2, dim_feedforward=16, dropout=0, recurrent_depth=1,
        window_size=2, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0,
        diffusion_steps=4)
    first, second = model.decoder.layers
    assert first is not second
    assert first.linear1.weight.data_ptr() != second.linear1.weight.data_ptr()
    target = torch.randint(0, 6, (2, 8))
    model.backward_weighted_loss(target, torch.ones_like(target, dtype=torch.float),
                                 prompt_ids=torch.ones((2, 2), dtype=torch.long))
    assert first.linear1.weight.grad is not None and first.linear1.weight.grad.abs().sum() > 0
    assert second.linear1.weight.grad is not None and second.linear1.weight.grad.abs().sum() > 0
    folder = tmp_path / 'dit'; folder.mkdir()
    torch.save({'model_state':model.state_dict(), 'grid_size':(2,2,2), 'text_vocab_size':12,
        'block_vocab_size':6, 'd_model':8, 'nhead':2, 'layers':2, 'dim_feedforward':16,
        'recurrent_depth':1, 'diffusion_steps':4}, folder / 'model.pt')
    monkeypatch.setattr(model_manager, 'MODELS_DIR', tmp_path)
    registry = ModelRegistry(); registry.discover()
    assert registry.get('dit').diffusion_steps == 4
    clone = VoxelTransformer(12, 6, grid_size=(2, 2, 2), d_model=8, nhead=2,
        num_layers=2, dim_feedforward=16, dropout=0, recurrent_depth=1,
        window_size=2, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0,
        diffusion_steps=4)
    clone.load_state_dict(torch.load(folder / 'model.pt', map_location='cpu')['model_state'])
    output = clone.generate(torch.ones((1,2), dtype=torch.long), num_steps=2, temperature=0)
    assert output.shape == (1,2,2,2) and output.max() < 6


@pytest.mark.parametrize("weight_scale", [1.0, 0.001])
@pytest.mark.parametrize("recurrent_depth", [1, 2])
def test_split_diffusion_loss_and_gradients_match_full_batch(weight_scale, recurrent_depth):
    import copy
    from app.grad_accum import iter_dit_diffusion_micro_batches, per_voxel_weight
    torch.manual_seed(123)
    model = VoxelTransformer(12, 6, grid_size=(2, 2, 2), d_model=8, nhead=2,
        num_layers=2, dim_feedforward=16, dropout=0, recurrent_depth=recurrent_depth,
        window_size=2, tread_ratio=0, ssa_topk=0, voxel_mask_ratio=0, diffusion_steps=4)
    split_model = copy.deepcopy(model)
    ids = torch.tensor([[0,1,2,0,3,0,2,1], [2,2,3,4,5,0,0,0], [0,0,0,0,2,4,1,0]])
    batch = {'voxel_ids': ids, 'prompt_ids': torch.ones((3,2), dtype=torch.long),
             'sample_weight': torch.tensor([1., 3., 0.2]) * weight_scale,
             'per_air_weight': torch.tensor([.1,.5,.2]),
             'per_block_weight': torch.tensor([1.,.2,2.])}
    parts = list(iter_dit_diffusion_micro_batches(batch, 1, 4))
    mask = torch.cat([p['diffusion_mask'] for p, _ in parts])
    times = torch.cat([p['diffusion_time'] for p, _ in parts])
    weights = per_voxel_weight(ids, batch, 3)
    full_loss = model.backward_weighted_loss(ids, weights, chunk_voxels=3,
        prompt_ids=batch['prompt_ids'], diffusion_mask=mask, diffusion_time=times)
    split_loss = 0.0
    for part, share in parts:
        local_weights = per_voxel_weight(part['voxel_ids'], part, 1)
        loss = split_model.backward_weighted_loss(part['voxel_ids'], local_weights,
            chunk_voxels=3, grad_scale=share, prompt_ids=part['prompt_ids'],
            diffusion_mask=part['diffusion_mask'], diffusion_time=part['diffusion_time'])
        split_loss += share * loss
    assert split_loss == pytest.approx(full_loss, rel=2e-5, abs=1e-7)
    for (name, p), (_, q) in zip(model.named_parameters(), split_model.named_parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-6, msg=name)


def test_spatial_summary_residual_does_not_double_at_each_layer():
    from model import LocalWindowDecoderLayer
    layer = LocalWindowDecoderLayer(d_model=4, nhead=2, dim_feedforward=8,
        dropout=0, window_size=2, tread_ratio=0, ssa_topk=2, ssa_normalize=True)
    # Two windows with an identical nonconstant summary trigger the old doubling.
    windows = torch.tensor([1., -1., 2., -2.]).reshape(1,1,4).expand(2,8,4).clone()
    meta = (1, 4, 2, 2, 4, 2, 1, 1, 2, (0,0,0))
    stable = windows.clone()
    legacy = windows.clone()
    for _ in range(10):
        layer.ssa_normalize = True
        stable = layer._spatial_sparse_attention(stable, meta)
        layer.ssa_normalize = False
        legacy = layer._spatial_sparse_attention(legacy, meta)
    assert torch.isfinite(stable).all()
    assert stable.abs().max() < 5
    torch.testing.assert_close(legacy, windows * 1024)


def test_stable_spatial_attention_ignores_padded_voxels():
    from model import LocalWindowDecoderLayer
    torch.manual_seed(26)
    layer = LocalWindowDecoderLayer(4, 2, 8, 0, 2, tread_ratio=0, ssa_topk=2, ssa_normalize=True)
    meta = (1, 4, 2, 2, 4, 2, 1, 1, 2, (0,0,0))
    padding = torch.tensor([[False]*4 + [True]*4, [False]*4 + [True]*4])
    windows = torch.randn(2, 8, 4)
    changed = windows.clone(); changed[padding] = 10000
    a = layer._spatial_sparse_attention(windows, meta, padding)
    b = layer._spatial_sparse_attention(changed, meta, padding)
    torch.testing.assert_close(a[~padding], b[~padding], rtol=1e-5, atol=1e-5)


def test_stable_spatial_attention_is_invariant_to_signal_scale():
    from model import LocalWindowDecoderLayer
    torch.manual_seed(13)
    layer = LocalWindowDecoderLayer(4, 2, 8, 0, 2, tread_ratio=0, ssa_topk=2, ssa_normalize=True)
    meta = (1, 4, 2, 2, 4, 2, 1, 1, 2, (0,0,0))
    windows = torch.randn(2, 8, 4)
    residual = layer._spatial_sparse_attention(windows, meta) - windows
    scaled = windows * 100
    scaled_residual = layer._spatial_sparse_attention(scaled, meta) - scaled
    torch.testing.assert_close(residual, scaled_residual, rtol=1e-3, atol=2e-5)
