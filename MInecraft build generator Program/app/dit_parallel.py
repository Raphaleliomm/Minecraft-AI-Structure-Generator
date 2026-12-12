"""Synchronous DiT micro-batch training on one or more devices."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch


class DiTParallel:
    """Replicate a model and sum independently computed, already weighted gradients."""

    def __init__(self, model, devices):
        self.devices = [torch.device(device) for device in devices]
        if not self.devices:
            raise ValueError("At least one device is required")
        self.models = [model] + [copy.deepcopy(model).to(device) for device in self.devices[1:]]
        self.pool = ThreadPoolExecutor(max_workers=len(self.devices)) if len(self.devices) > 1 else None

    def _run(self, index, batches, compute):
        device, model = self.devices[index], self.models[index]
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with context:
            loss = sum(compute(model, batch, share, device) * share for batch, share in batches)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return loss

    def backward(self, batches, compute):
        """Run (micro-batch, global loss share) pairs and accumulate on the first model."""
        groups = [[] for _ in self.models]
        for index, batch in enumerate(batches):
            groups[index % len(groups)].append(batch)
        for model in self.models:
            model.zero_grad(set_to_none=True)
        if self.pool is None:
            losses = [self._run(0, groups[0], compute)]
        else:
            jobs = [self.pool.submit(self._run, i, group, compute)
                    for i, group in enumerate(groups) if group]
            losses = [job.result() for job in jobs]
        primary = list(self.models[0].parameters())
        with torch.no_grad():
            for replica in self.models[1:]:
                for target, source in zip(primary, replica.parameters()):
                    if source.grad is not None:
                        grad = source.grad.to(target.device)
                        if target.grad is None:
                            target.grad = grad
                        else:
                            target.grad.add_(grad)
        return sum(losses)

    def synchronize(self):
        """Copy updated parameters and buffers to replicas after the optimizer step."""
        with torch.no_grad():
            for replica in self.models[1:]:
                for target, source in zip(replica.parameters(), self.models[0].parameters()):
                    target.copy_(source)
                for target, source in zip(replica.buffers(), self.models[0].buffers()):
                    target.copy_(source)
        for device in self.devices[1:]:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
