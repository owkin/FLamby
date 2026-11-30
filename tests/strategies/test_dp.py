import numpy as np
import pytest
import torch
from opacus.data_loader import DPDataLoader
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from flamby.strategies import Cyclic, FedAdam, FedAvg, FedProx, Scaffold
from flamby.strategies.fed_avg_fine_tuning import FedAvgFineTuning

DELTA = 1e-5


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _tiny_problem():
    torch.manual_seed(0)
    x = torch.tensor([[-1.0], [0.0], [1.0], [2.0]])
    y = (x > 0).float()
    dataset = TensorDataset(x, y)
    loaders = [DataLoader(dataset, batch_size=1) for _ in range(2)]
    return loaders, nn.Linear(1, 1), nn.BCEWithLogitsLoss()


def _dp_kwargs(epsilon=10.0):
    return {
        "dp_target_epsilon": epsilon,
        "dp_target_delta": DELTA,
        "dp_max_grad_norm": 1.0,
    }


@pytest.mark.parametrize("strategy_cls", [FedAvg, FedAdam])
def test_dp_strategy_accounting_and_empty_batches(strategy_cls):
    loaders, model, loss = _tiny_problem()
    strategy = strategy_cls(
        training_dataloaders=loaders,
        model=model,
        loss=loss,
        optimizer_class=torch.optim.SGD,
        learning_rate=0.1,
        num_updates=20,
        nrounds=2,
        seed=42,
        log=False,
        **_dp_kwargs(),
    )

    batch_sizes = []
    for _model in strategy.models_list:
        _model.model.register_forward_pre_hook(
            lambda module, args, store=batch_sizes: store.append(args[0].shape[0])
        )

    strategy.run()

    # The strategy must consume the loader actually returned by Opacus.
    assert isinstance(
        strategy.training_dataloaders_with_memory[0]._dataloader, DPDataLoader
    )
    # Poisson sampling really produced empty batches, and they were still stepped.
    assert batch_sizes.count(0) > 0
    assert any(size > 0 for size in batch_sizes)
    assert len(batch_sizes) == 2 * 2 * 20

    for _model in strategy.models_list:
        engine = _model._privacy_engine
        assert sum(steps for _, _, steps in engine.accountant.history) == 40
        assert engine.get_epsilon(DELTA) <= 10.0 + 0.01
        assert all(torch.isfinite(p).all() for p in _model.model.parameters())


def test_dp_budget_rejects_repeated_and_zero_horizon():
    loaders, model, loss = _tiny_problem()
    strategy = FedAvg(
        training_dataloaders=loaders,
        model=model,
        loss=loss,
        optimizer_class=torch.optim.SGD,
        learning_rate=0.1,
        num_updates=2,
        nrounds=1,
        seed=1,
        **_dp_kwargs(),
    )
    strategy.run()

    params_before = strategy.models_list[0]._get_current_params()
    seen_before = [m.num_batches_seen for m in strategy.models_list]
    with pytest.raises(RuntimeError, match="privacy budget"):
        strategy.perform_round()
    assert [m.num_batches_seen for m in strategy.models_list] == seen_before
    params_after = strategy.models_list[0]._get_current_params()
    assert all(
        np.array_equal(before, after)
        for before, after in zip(params_before, params_after)
    )

    for horizon in ({"nrounds": 0, "num_updates": 2}, {"nrounds": 1, "num_updates": 0}):
        with pytest.raises(ValueError):
            FedAvg(
                training_dataloaders=loaders,
                model=model,
                loss=loss,
                optimizer_class=torch.optim.SGD,
                learning_rate=0.1,
                seed=1,
                **_dp_kwargs(),
                **horizon,
            )


def test_dp_seed_is_client_specific_and_reproducible():
    def local_streams_and_params():
        loaders, model, loss = _tiny_problem()
        strategy = FedAvg(
            training_dataloaders=loaders,
            model=model,
            loss=loss,
            optimizer_class=torch.optim.SGD,
            learning_rate=0.1,
            num_updates=5,
            nrounds=1,
            seed=7,
            **_dp_kwargs(),
        )
        # Draw the noise stream each client will actually use, before training,
        # so equal-noise implementations fail independently of sampling luck.
        streams = []
        for _model in strategy.models_list:
            generator = _model._optimizer.generator
            state = generator.get_state()
            streams.append(torch.rand(3, generator=generator).tolist())
            generator.set_state(state)
        for _model, dataloader in zip(
            strategy.models_list, strategy.training_dataloaders_with_memory
        ):
            strategy._local_optimization(_model, dataloader)
        params = [
            np.concatenate([p.detach().numpy().ravel() for p in m.model.parameters()])
            for m in strategy.models_list
        ]
        return streams, params

    first_streams, first_params = local_streams_and_params()
    second_streams, second_params = local_streams_and_params()

    # Identical data and initialisation: the per-client noise streams must
    # differ from each other and be reproducible across runs.
    assert first_streams[0] != first_streams[1]
    assert first_streams == second_streams
    for first, second in zip(first_params, second_params):
        assert np.allclose(first, second)


def test_dp_fails_closed_for_unsupported_and_partial_configs():
    loaders, model, loss = _tiny_problem()
    common = {
        "training_dataloaders": loaders,
        "model": model,
        "loss": loss,
        "optimizer_class": torch.optim.SGD,
        "learning_rate": 0.1,
        "num_updates": 2,
        "nrounds": 1,
    }

    for strategy_cls, extra in (
        (FedProx, {"mu": 0.1}),
        (Scaffold, {}),
        (Cyclic, {}),
    ):
        with pytest.raises(NotImplementedError):
            strategy_cls(**common, **_dp_kwargs(), **extra)

    for partial in (
        {"dp_target_epsilon": 1.0},
        {"dp_target_delta": DELTA},
        {"dp_max_grad_norm": 1.0},
        {"dp_target_epsilon": 1.0, "dp_target_delta": DELTA},
    ):
        with pytest.raises(ValueError):
            FedAvg(**common, **partial)

    with pytest.raises(ValueError):
        FedAvg(**common, log=True, **_dp_kwargs())

    with pytest.raises(ValueError):
        FedAvg(**common, **_dp_kwargs(epsilon=0.0))


class _ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))

    def forward(self, x):
        return self.weight.expand(x.shape[0], 1)


def test_non_dp_loaders_and_fine_tuning_constructor():
    loaders = [
        DataLoader(
            TensorDataset(torch.zeros(1, 1), torch.tensor([[3.0]])), batch_size=1
        ),
        DataLoader(
            TensorDataset(torch.zeros(1, 1), torch.tensor([[5.0]])), batch_size=1
        ),
    ]
    strategy = FedAvg(
        training_dataloaders=loaders,
        model=_ScalarModel(),
        loss=nn.MSELoss(),
        optimizer_class=torch.optim.SGD,
        learning_rate=0.1,
        num_updates=1,
        nrounds=1,
    )

    # Non-DP keeps the caller's loaders untouched and in their original order.
    for original, wrapped in zip(loaders, strategy.training_dataloaders_with_memory):
        assert wrapped._dataloader is original
        assert len(wrapped) == 1

    models = strategy.run()
    # Client deltas are 0.4 and 0.8, so the weighted average is 1.0 + 0.6.
    assert models[0].weight.item() == pytest.approx(1.6)
    assert models[1].weight.item() == pytest.approx(1.6)
    assert not hasattr(strategy.models_list[0], "_privacy_engine")

    fine_tuning = FedAvgFineTuning(
        training_dataloaders=loaders,
        model=_ScalarModel(),
        loss=nn.MSELoss(),
        optimizer_class=torch.optim.SGD,
        learning_rate=0.1,
        num_updates=1,
        nrounds=1,
        num_fine_tuning_steps=1,
    )
    assert fine_tuning.num_fine_tuning_steps == 1
