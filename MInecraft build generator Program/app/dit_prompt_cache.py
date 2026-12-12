"""In-memory hidden states for the frozen DiT text encoder."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch.nn.utils.rnn import pad_sequence


class DiTPromptCache:
    """Encode each distinct prompt once; keep variable-length rows on the CPU."""

    def __init__(self, prompts: Iterable[str], encoder,
                 progress: Callable[[int, int], None] | None = None):
        unique_prompts = list(dict.fromkeys(prompts))
        self._rows: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for index, prompt in enumerate(unique_prompts, start=1):
            with torch.no_grad():
                encoded = encoder([prompt])
            hidden = encoded["last_hidden_state"][0].detach().cpu().contiguous()
            mask = encoded["attention_mask"][0].detach().cpu().contiguous()
            if hidden.ndim != 2 or mask.ndim != 1 or hidden.shape[0] != mask.shape[0]:
                raise ValueError("Text encoder returned invalid hidden states or attention mask")
            if not torch.isfinite(hidden).all():
                raise ValueError(f"Text encoder returned non-finite hidden states for prompt {index}")
            if not mask.bool().any():
                raise ValueError(f"Text encoder returned an empty attention mask for prompt {index}")
            self._rows[prompt] = (hidden, mask)
            if progress and (index == 1 or index % 25 == 0 or index == len(unique_prompts)):
                progress(index, len(unique_prompts))

    def batch(self, prompts: Iterable[str], *, device: torch.device,
              dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self._rows[prompt] for prompt in prompts]
        hidden = pad_sequence([row[0] for row in rows], batch_first=True)
        mask = pad_sequence([row[1] for row in rows], batch_first=True)
        return hidden.to(device=device, dtype=dtype), mask.to(device=device)
