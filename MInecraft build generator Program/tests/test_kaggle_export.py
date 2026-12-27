import ast
import json
import zipfile

import pytest
import torch

from dataset import discover_examples, save_schem
from kaggle_export import _create_notebook, _package_training_data
from app.transformer_encoder import ENCODER_HIDDEN_DIMS


@pytest.mark.parametrize("allow_vertical", [False, True])
def test_transformer_notebook_uses_valid_settings_and_memory_plan(tmp_path, allow_vertical):
    _create_notebook(tmp_path, epochs=2, batch_size=4, learning_rate=0.001,
                     aug_diversity=1, allow_vertical=allow_vertical,
                     grid_size=(16, 16, 16), model_type="transformer")
    notebook = json.loads((tmp_path / "kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for code in cells:
        compile(code, "notebook", "exec")
    settings = next(code for code in cells if "ALLOW_VERTICAL =" in code)
    assignment = next(node for node in ast.parse(settings).body
                      if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "ALLOW_VERTICAL"
                              for target in node.targets))
    assert ast.literal_eval(assignment.value) is allow_vertical
    training = next(code for code in cells if "backward_weighted_loss" in code)
    assert "chunk_voxels=plan.chunk_voxels" in training
    model = next(code for code in cells if "plan_transformer_training(" in code)
    assert "persistent_workers=True" in model
    assert any('prompt_tokenizer.save("prompt_vocab.json")' in code for code in cells)
    assert any('voxel_tokenizer.save("block_vocab.json")' in code for code in cells)


def test_packaging_preserves_prompt_precedence_and_distinct_roots(tmp_path):
    roots = [tmp_path / "first" / "data", tmp_path / "second" / "data"]
    for root in roots:
        root.mkdir(parents=True)
        save_schem(root / "house.schem", torch.zeros((2, 2, 2), dtype=torch.long), ["minecraft:air"])
    (roots[0] / "house.txt").write_text("wrong sidecar", encoding="utf-8")
    prompts = ["name: keep this", "a --- b", "duplicate", "duplicate"]
    (roots[0] / "prompts.json").write_text(json.dumps({"house.schem": prompts}), encoding="utf-8")
    (roots[1] / "house.txt").write_text("second house", encoding="utf-8")
    output = tmp_path / "export"
    output.mkdir()
    _package_training_data(output, [str(root) for root in roots])
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(output / "training_data.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        archive.extractall(extracted)
    examples = discover_examples(extracted)
    assert sorted(prompt for _, prompt in examples) == sorted(prompts + ["second house"])
    assert len({path for path, _ in examples}) == 2


def test_tf_diffusion_single_channel_multiplier_is_tuple(tmp_path):
    _create_notebook(tmp_path, epochs=1, batch_size=1, learning_rate=0.001,
                     aug_diversity=0, allow_vertical=False, grid_size=(16, 16, 16),
                     model_type="transformer_diffusion",
                     tf_unet_config={"channel_multipliers": (1,)})
    notebook = json.loads((tmp_path / "kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for code in cells:
        compile(code, "notebook", "exec")
    model = next(code for code in cells if "TransformerDiffusionModel(" in code)
    assert model.count("channel_multipliers=(1,)") == 2


def test_transformer_encoder_dimension_defaults_to_selected_encoder(tmp_path):
    name = next(iter(ENCODER_HIDDEN_DIMS))
    _create_notebook(tmp_path, epochs=1, batch_size=1, learning_rate=0.001,
                     aug_diversity=0, allow_vertical=False, grid_size=(16, 16, 16),
                     model_type="transformer", encoder_name=name)
    notebook = json.loads((tmp_path / "kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    model = next("".join(cell["source"]) for cell in notebook["cells"]
                 if "SharedWeightVoxelTransformer(" in "".join(cell["source"]))
    assert f"text_input_dim={ENCODER_HIDDEN_DIMS[name]}" in model


def test_notebook_uses_independent_diffusion_layers(tmp_path):
    _create_notebook(tmp_path, epochs=1, batch_size=1, learning_rate=0.001,
                     aug_diversity=0, allow_vertical=False, grid_size=(16, 16, 16),
                     model_type="transformer", architecture={"num_layers": 3, "recurrent_depth": 4})
    notebook = json.loads((tmp_path / "kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    model = next(code for code in cells if "SharedWeightVoxelTransformer(" in code)
    training = next(code for code in cells if "backward_weighted_loss" in code)
    assert "num_layers=3" in model and "recurrent_depth=1" in model
    assert "'recurrent_depth': 1" in training


@pytest.mark.parametrize("schedule,expected", [("constant", "LambdaLR"), ("cosine", "CosineAnnealingLR")])
def test_notebook_uses_selected_learning_rate_schedule(tmp_path, schedule, expected):
    _create_notebook(tmp_path, epochs=2, batch_size=1, learning_rate=0.001,
                     aug_diversity=0, allow_vertical=False, grid_size=(16, 16, 16),
                     model_type="transformer", lr_schedule=schedule)
    notebook = json.loads((tmp_path / "kaggle_notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    model = next(code for code in cells if "plan_transformer_training(" in code)
    training = next(code for code in cells if "backward_weighted_loss" in code)
    compile(model, "notebook", "exec")
    assert expected in model
    assert f"'lr_schedule': '{schedule}'" in training
    assert training.index("apply_optimizer_step") < training.index("scheduler.step()")


@pytest.mark.parametrize("encoder", ["Phi-3.5-mini", "T5-small"])
def test_tf_notebook_uses_final_encoder_state(encoder):
    from kaggle_export import _build_tf_diffusion_model_code, _build_tf_diffusion_train_code

    model = _build_tf_diffusion_model_code(8, [1, 2], 8, 2, encoder)
    train = _build_tf_diffusion_train_code(75, encoder)
    ast.parse(model)
    ast.parse(train)
    assert "outputs.last_hidden_state" in train
    assert "output_hidden_states=True" not in train
    if "t5" not in encoder.lower():
        assert "encoder = AutoModel.from_pretrained" in model
        assert "use_cache=False" in train
