import copy
from types import SimpleNamespace

import pytest
import torch

from app.dit_tpu_training import expand_model, fresh_model, verify_vocabularies
from app.dit_xla import backward_xla_loss
from dataset import PromptTokenizer, VoxelTokenizer
from model import VoxelTransformer


def test_fresh_model_starts_at_epoch_zero_and_randomly_initializes_all_layers():
    blocks = VoxelTokenizer({"minecraft:air": 0, "minecraft:stone": 1})
    dataset = SimpleNamespace(voxel_tokenizer=blocks, prompt_tokenizer=PromptTokenizer())
    model, metadata = fresh_model(dataset)
    assert metadata["epoch"] == 0
    assert metadata["training_from_scratch"] is True
    assert metadata["block_vocab_size"] == 2
    assert model.diffusion_steps == 20
    assert len(model.decoder.layers) == 14
    # Expansion zeroes these projections; a fresh run must initialize them normally.
    assert all(torch.count_nonzero(layer.linear2.weight) > 0 for layer in model.decoder.layers)


def test_scratch_export_does_not_bundle_or_require_checkpoint(tmp_path):
    import json
    import zipfile
    from kaggle_tpu_export import export
    export(tmp_path, None, 'user/source', 'user/kernel', 'user/data')
    with zipfile.ZipFile(tmp_path / 'source-upload/tpu-source.zip') as archive:
        assert not any(name.startswith('resume/') for name in archive.namelist())
        assert 'app/dit_tpu_training.py' in archive.namelist()
    notebook = json.loads((tmp_path / 'train.ipynb').read_text())
    launch = ''.join(notebook['cells'][-1]['source'])
    assert 'epochs=160' in launch
    assert 'from_scratch=True' in launch
    assert 'resume/model.pt' not in launch


def test_resume_vocab_ignores_entity_order_but_rejects_changed_ids(tmp_path):
    blocks = VoxelTokenizer({"minecraft:air": 0, "minecraft:stone": 1})
    blocks.block_entity_types = {"minecraft:chest", "minecraft:sign"}
    prompts = PromptTokenizer()
    blocks.save(tmp_path / "block_vocab.json")
    prompts.save(tmp_path / "prompt_vocab.json")
    dataset = SimpleNamespace(voxel_tokenizer=blocks, prompt_tokenizer=prompts)
    import json
    path = tmp_path / "block_vocab.json"
    data = json.loads(path.read_text())
    data["block_entity_types"].reverse()
    path.write_text(json.dumps(data))
    verify_vocabularies(dataset, tmp_path)
    data["block_to_id"]["minecraft:stone"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="block IDs"):
        verify_vocabularies(dataset, tmp_path)


def test_expansion_preserves_weights_and_can_train_and_reload():
    torch.manual_seed(6)
    old = VoxelTransformer(8, 9, (2, 2, 2), 8, 2, 2, 16, dropout=0,
                           text_input_dim=6, text_encoder_name="Phi-3.5-mini",
                           diffusion_steps=4, window_size=2, tread_ratio=0,
                           voxel_mask_ratio=0)
    ckpt = dict(text_vocab_size=8, block_vocab_size=9, grid_size=(2, 2, 2),
                d_model=8, nhead=2, layers=2, dim_feedforward=16, dropout=0,
                recurrent_depth=1, window_size=2, text_input_dim=6,
                text_encoder_name="Phi-3.5-mini", diffusion_steps=4,
                ssa_normalize=True, tread_ratio=0, voxel_mask_ratio=0,
                model_state=copy.deepcopy(old.state_dict()), epoch=12, loss=1.9)
    model, metadata = expand_model(ckpt, 4)
    assert metadata["layers"] == 4
    assert model.num_parameters > old.num_parameters
    for key, value in old.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], value)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = backward_xla_loss(
            model, torch.randint(0, 9, (1, 8)), torch.ones(1, 8),
            prompt_embeddings=torch.randn(1, 3, 6),
            prompt_attention_mask=torch.ones(1, 3, dtype=torch.bool),
            diffusion_mask=torch.ones(1, 8, dtype=torch.bool),
            diffusion_time=torch.ones(1), chunk_voxels=3)
        assert torch.isfinite(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    ckpt = dict(metadata, model_state=model.state_dict())
    reloaded, _ = expand_model(ckpt, 4)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], value)


def test_expansion_rejects_missing_original_weights():
    model = VoxelTransformer(8, 9, (2, 2, 2), 8, 2, 1, 16, text_input_dim=6,
                             diffusion_steps=4)
    state = model.state_dict()
    del state["position_embedding.weight"]
    ckpt = dict(text_vocab_size=8, block_vocab_size=9, grid_size=(2, 2, 2),
                d_model=8, nhead=2, layers=1, dim_feedforward=16,
                window_size=8, text_input_dim=6, text_encoder_name="Phi-3.5-mini",
                diffusion_steps=4, ssa_normalize=True, model_state=state)
    with pytest.raises(ValueError, match="Unexpected checkpoint keys"):
        expand_model(ckpt, 2)
