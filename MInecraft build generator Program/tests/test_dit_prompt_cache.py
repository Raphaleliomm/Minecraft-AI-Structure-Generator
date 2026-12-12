from types import SimpleNamespace

import torch
import pytest

from app.dit_prompt_cache import DiTPromptCache
from kaggle_export import _build_transformer_model_code, _build_transformer_train_code


def test_cache_deduplicates_and_reorders_variable_length_prompts():
    calls = []

    def encoder(prompts):
        assert not torch.is_grad_enabled()
        prompt = prompts[0]
        calls.append(prompt)
        length = len(prompt)
        return {"last_hidden_state": torch.full((1, length, 2), float(length)),
                "attention_mask": torch.ones((1, length), dtype=torch.long)}

    examples = [SimpleNamespace(prompt=prompt) for prompt in ["a", "long", "a"]]
    cache = DiTPromptCache((example.prompt for example in examples), encoder)
    hidden, mask = cache.batch(["long", "a", "long"], device=torch.device("cpu"), dtype=torch.float64)
    assert calls == ["a", "long"]
    assert hidden.shape == (3, 4, 2) and hidden.dtype == torch.float64
    assert hidden[1, 0, 0] == 1 and hidden[1, 1:].count_nonzero() == 0
    assert mask.tolist() == [[1, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1]]
    cache.batch(["a"], device=torch.device("cpu"), dtype=torch.float32)
    assert calls == ["a", "long"]


def test_kaggle_dit_precomputes_prompt_cache_once():
    model = _build_transformer_model_code(16, 2, 1, 32, text_encoder_name="encoder", context_dim=8)
    training = _build_transformer_train_code(75, 16, 2, 1, 32,
                                             text_encoder_name="encoder", context_dim=8)
    compile(model, "model cell", "exec")
    compile(training, "training cell", "exec")
    assert "DiTPromptCache(" in model
    assert model.index("del dit_encoder") < model.index("plan = plan_transformer_training(")
    assert model.index("torch.cuda.empty_cache()") < model.index("plan = plan_transformer_training(")
    assert "prompt_cache.batch(" in training
    assert "dit_encoder(" not in training


@pytest.mark.parametrize("hidden,mask,message", [
    (torch.tensor([[[float('nan'), 0.0]]]), torch.ones((1, 1)), "non-finite"),
    (torch.zeros((1, 1, 2)), torch.zeros((1, 1)), "empty attention mask"),
])
def test_cache_rejects_invalid_encoder_output(hidden, mask, message):
    def encoder(_):
        return {"last_hidden_state": hidden, "attention_mask": mask}
    with pytest.raises(ValueError, match=message):
        DiTPromptCache(["example"], encoder)
