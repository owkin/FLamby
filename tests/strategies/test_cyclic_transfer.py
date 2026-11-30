"""Focused regression tests for cyclic weight transfer (issue #311).

Tiny in-memory CPU datasets only; no dataset downloads.
"""

import functools

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from flamby.strategies.cyclic import Cyclic
from flamby.strategies.utils import check_exchange_compliance

LR = 0.1
# One scalar sample per client keeps every update hand-checkable:
# grad = 2 * (w - target), w <- w - LR * grad.
TARGETS = {0: 3.0, 1: 5.0, 2: 7.0}


class BatchNormModel(nn.Module):
    """Test-only model whose buffers (running stats) must follow the weights."""

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(2)
        self.linear = nn.Linear(2, 1)

    def forward(self, x):
        return self.linear(self.bn(x))


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Keep these small tests on CPU even when CUDA is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _loader(xs, ys, batch_size=None):
    x = torch.tensor(xs, dtype=torch.float32)
    y = torch.tensor(ys, dtype=torch.float32)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size or len(xs))


def _scalar_client(target):
    return _loader([[1.0]], [[target]])


def _scalar_model(weight=1.0):
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(weight)
    return model


def _weight(model):
    return model.weight.detach().item()


def _cyclic(loaders, model, nrounds, **kwargs):
    kwargs.setdefault("optimizer_class", torch.optim.SGD)
    return Cyclic(
        training_dataloaders=loaders,
        model=model,
        loss=nn.MSELoss(),
        learning_rate=LR,
        num_updates=1,
        nrounds=nrounds,
        **kwargs,
    )


def _assert_weights(returned, expected):
    assert [_weight(m) for m in returned] == pytest.approx([expected] * len(returned))


def test_sequential_transfer_returns_final_model_for_every_client():
    """Two rounds: 1.0 -> 1.4 -> 2.12, with client 1 training last."""
    loaders = [_scalar_client(TARGETS[c]) for c in range(3)]

    returned = _cyclic(
        loaders, _scalar_model(), nrounds=2, deterministic_cycle=True
    ).run()

    assert len(returned) == 3
    _assert_weights(returned, 2.12)


def test_reshuffle_boundary_continues_from_last_trained_client():
    """Orders 1,2,0 then 2,0,1 must continue the same model across cycles."""
    loaders = [_scalar_client(TARGETS[c]) for c in range(3)]

    returned = _cyclic(
        loaders,
        _scalar_model(),
        nrounds=6,
        deterministic_cycle=False,
        rng=np.random.default_rng(8),
    ).run()

    # Targets 5,7,3,7,3,5; resetting transfer at the boundary gives 3.83008.
    _assert_weights(returned, 3.846464)


def test_optimizer_state_is_client_local_but_preserved_on_revisit():
    """Momentum stays with its client, weights move.

    0 -> 1.4, 1 -> 2.12, then client 0 again: grad = 2*(2.12-3) = -1.76 and the
    retained buffer 0.9*-4.0 - 1.76 = -5.36 give w = 2.12 + 0.536 = 2.656.
    A reset buffer gives 2.296; a shared or transferred one gives 3.556.
    """
    loaders = [_scalar_client(TARGETS[0]), _scalar_client(TARGETS[1])]

    returned = _cyclic(
        loaders,
        _scalar_model(),
        nrounds=3,
        optimizer_class=functools.partial(torch.optim.SGD, momentum=0.9),
        deterministic_cycle=True,
    ).run()

    _assert_weights(returned, 2.656)


def test_batchnorm_buffers_are_transferred():
    """Running stats are buffers and must follow the weights.

    client 0 x=[[1,2],[3,4]]: mean [2,3], var [2,2] -> [0.2,0.3]/[1.1,1.1]
    client 1 x=[[0,0],[2,2]]: mean [1,1], var [2,2] -> [0.28,0.37]/[1.19,1.19]
    Without buffer transfer the second client ends at [0.1,0.1]/[1.1,1.1].
    """
    model = BatchNormModel()
    with torch.no_grad():
        model.linear.weight.zero_()
        model.linear.bias.zero_()
    loaders = [
        _loader([[1.0, 2.0], [3.0, 4.0]], [[1.0], [0.0]]),
        _loader([[0.0, 0.0], [2.0, 2.0]], [[0.0], [1.0]]),
    ]

    returned = _cyclic(loaders, model, nrounds=2, deterministic_cycle=True).run()

    for client_model in returned:
        assert client_model.bn.running_mean.tolist() == pytest.approx([0.28, 0.37])
        assert client_model.bn.running_var.tolist() == pytest.approx([1.19, 1.19])


def test_loader_position_is_preserved_across_revisits():
    """A revisit must continue the client's own batch sequence.

    Clients 0 and 1 each hold two batches (targets 3,1 and 5,2). Rounds
    0,1,0,1 use 3,5,1,2: 1.0 -> 1.4 -> 2.12 -> 1.896 -> 1.9168.
    Rebuilding the iterators each round would reuse 3 and 5 (-> 2.8368).
    """
    loaders = [
        _loader([[1.0], [1.0]], [[3.0], [1.0]], batch_size=1),
        _loader([[1.0], [1.0]], [[5.0], [2.0]], batch_size=1),
    ]

    returned = _cyclic(
        loaders, _scalar_model(), nrounds=4, deterministic_cycle=True
    ).run()

    _assert_weights(returned, 1.9168)


def test_single_client_keeps_training_every_round():
    """Three rounds on target 3: 1.0 -> 1.4 -> 1.72 -> 1.976."""
    returned = _cyclic(
        [_scalar_client(3.0)], _scalar_model(), nrounds=3, deterministic_cycle=True
    ).run()

    _assert_weights(returned, 1.976)


def test_zero_rounds_returns_initialized_models():
    loaders = [_scalar_client(TARGETS[0]), _scalar_client(TARGETS[1])]

    returned = _cyclic(
        loaders, _scalar_model(), nrounds=0, deterministic_cycle=True
    ).run()

    assert len(returned) == 2
    _assert_weights(returned, 1.0)


def test_communication_payload_is_flat_full_state():
    """The callback receives the flat state actually transferred.

    BatchNorm1d(2) + Linear(2, 1), float32: bn.weight/bias/running_mean/
    running_var 8 bytes each, num_batches_tracked 8 (int64), linear.weight 8,
    linear.bias 4 -> 52. Parameters only is 28; all float tensors is 44.
    """
    loaders = [
        _loader([[1.0, 2.0], [3.0, 4.0]], [[1.0], [0.0]]),
        _loader([[0.0, 0.0], [2.0, 2.0]], [[0.0], [1.0]]),
    ]
    payloads = []

    def count_bits(payload):
        payloads.append(payload)
        return check_exchange_compliance(payload, max_bytes=10_000)

    _cyclic(
        loaders,
        BatchNormModel(),
        nrounds=2,
        deterministic_cycle=True,
        bits_counting_function=count_bits,
    ).run()

    assert len(payloads) == 2
    for payload in payloads:
        assert all(isinstance(item, np.ndarray) for item in payload)
        assert check_exchange_compliance(payload, max_bytes=10_000) == 52
