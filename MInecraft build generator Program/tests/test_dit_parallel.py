import copy

import torch

from app.dit_parallel import DiTParallel
from app.grad_accum import iter_micro_batches


def test_parallel_weighted_micro_batches_match_single_device_and_sync():
    torch.manual_seed(4)
    reference = torch.nn.Linear(2, 1)
    parallel = DiTParallel(copy.deepcopy(reference), ["cpu", "cpu"])
    batch = {"x": torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.], [9., 10.]]),
             "y": torch.tensor([[1.], [0.], [2.], [1.], [3.]]),
             "weight": torch.tensor([1., 4., 2., 3., 5.])}
    batches = list(iter_micro_batches(batch, 2, sample_mass=batch["weight"]))

    def compute(model, micro, share, device):
        losses = (model(micro["x"]) - micro["y"]).square().squeeze(-1)
        loss = (losses * micro["weight"]).sum() / micro["weight"].sum()
        (loss * share).backward()
        return float(loss.detach())

    expected = sum(compute(reference, micro, share, torch.device("cpu")) * share
                   for micro, share in batches)
    actual = parallel.backward(batches, compute)
    assert abs(expected - actual) < 1e-5
    for left, right in zip(reference.parameters(), parallel.models[0].parameters()):
        torch.testing.assert_close(left.grad, right.grad)
    optimizer = torch.optim.SGD(parallel.models[0].parameters(), lr=0.01)
    optimizer.step()
    parallel.synchronize()
    for primary, replica in zip(*[list(model.parameters()) for model in parallel.models]):
        torch.testing.assert_close(primary, replica)
    parallel.close()
