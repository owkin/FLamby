import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from flamby.benchmarks.benchmark_utils import evaluate_model_on_local_and_pooled_tests
from flamby.strategies import FedAvg
from flamby.utils import evaluate_model_on_tests


@pytest.fixture(autouse=True)
def force_cpu(monkeypatch):
    # The strategies' _Model moves models to CUDA when available, while the
    # reference forwards below run on CPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def mse_metric(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def linear_model(weight, bias):
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(weight)
        model.bias.fill_(bias)
    return model


def make_loader(inputs, targets, batch_size=2):
    dataset = TensorDataset(
        torch.tensor(inputs, dtype=torch.float32).reshape(-1, 1),
        torch.tensor(targets, dtype=torch.float32).reshape(-1, 1),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def test_local_models_are_paired_with_local_dataloaders_and_preds_remapped():
    model_0 = linear_model(1.0, 0.0)
    model_1 = linear_model(2.0, 1.0)
    local_dls = [
        make_loader([0.0, 1.0], [0.0, 0.0]),
        make_loader([2.0, 3.0], [1.0, 1.0]),
    ]
    pooled_dl = make_loader([4.0], [0.0])

    (
        perf,
        pooled_perf,
        y_true,
        y_pred,
        pooled_y_true,
        pooled_y_pred,
    ) = evaluate_model_on_local_and_pooled_tests(
        model_0,
        local_dls,
        pooled_dl,
        mse_metric,
        evaluate_model_on_tests,
        return_pred=True,
        local_models=[model_0, model_1],
    )

    # Each client test set is scored with its own model: hand-computed MSE.
    assert perf["client_test_0"] == pytest.approx(0.5)
    assert perf["client_test_1"] == pytest.approx(26.0)
    # The pooled test set is still scored with the model passed as `m`.
    assert pooled_perf["client_test_0"] == pytest.approx(16.0)

    assert set(y_true) == {"client_test_0", "client_test_1"}
    assert set(y_pred) == {"client_test_0", "client_test_1"}
    np.testing.assert_allclose(y_pred["client_test_0"], [[0.0], [1.0]])
    np.testing.assert_allclose(y_pred["client_test_1"], [[5.0], [7.0]])
    np.testing.assert_allclose(pooled_y_pred["client_test_0"], [[4.0]])

    with pytest.raises(ValueError, match="local_models"):
        evaluate_model_on_local_and_pooled_tests(
            model_0,
            local_dls,
            pooled_dl,
            mse_metric,
            evaluate_model_on_tests,
            local_models=[model_0],
        )

    # Segmentation wrappers return None predictions: keep that contract.
    def seg_evaluate_func(m, dls, metric, use_gpu=True, return_pred=False):
        perf = evaluate_model_on_tests(m, dls, metric, use_gpu=False)
        return (perf, None, None) if return_pred else perf

    seg_result = evaluate_model_on_local_and_pooled_tests(
        model_0,
        local_dls,
        pooled_dl,
        mse_metric,
        seg_evaluate_func,
        return_pred=True,
        local_models=[model_0, model_1],
    )
    assert set(seg_result[0]) == {"client_test_0", "client_test_1"}
    assert seg_result[0]["client_test_0"] == pytest.approx(0.5)
    assert seg_result[0]["client_test_1"] == pytest.approx(26.0)
    assert seg_result[2:] == (None, None, None, None)


def test_single_model_path_is_unchanged():
    model = linear_model(1.0, 0.0)
    local_dls = [
        make_loader([0.0, 1.0], [0.0, 0.0]),
        make_loader([2.0, 3.0], [1.0, 1.0]),
    ]
    pooled_dl = make_loader([4.0], [0.0])

    result = evaluate_model_on_local_and_pooled_tests(
        model, local_dls, pooled_dl, mse_metric, evaluate_model_on_tests
    )

    assert len(result) == 6
    perf, pooled_perf, y_true, y_pred, pooled_y_true, pooled_y_pred = result
    assert perf["client_test_0"] == pytest.approx(0.5)
    assert perf["client_test_1"] == pytest.approx(2.5)
    assert pooled_perf["client_test_0"] == pytest.approx(16.0)
    assert (y_true, y_pred, pooled_y_true, pooled_y_pred) == (None, None, None, None)


class TinyBNNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(1, 2)
        self.bn = torch.nn.BatchNorm1d(2)
        self.fc2 = torch.nn.Linear(2, 1)

    def forward(self, x):
        return self.fc2(self.bn(self.fc1(x)))


def test_fedavg_shares_parameters_but_keeps_local_bn_statistics():
    torch.manual_seed(0)
    model = TinyBNNet()
    train_dls = [
        make_loader([0.0, 0.5, 1.0, 1.5], [0.0, 0.0, 0.0, 0.0]),
        make_loader([10.0, 10.5, 11.0, 11.5], [1.0, 1.0, 1.0, 1.0]),
    ]
    strategy = FedAvg(
        training_dataloaders=train_dls,
        model=model,
        loss=torch.nn.MSELoss(),
        optimizer_class=torch.optim.SGD,
        learning_rate=0.01,
        num_updates=2,
        nrounds=1,
        seed=0,
    )
    models = strategy.run()
    assert len(models) == 2

    # Aggregation only touches model.parameters(): they are identical across
    # clients, while BatchNorm running statistics stay client-specific.
    for param_0, param_1 in zip(models[0].parameters(), models[1].parameters()):
        assert torch.equal(param_0, param_1)
    assert not torch.allclose(models[0].bn.running_mean, models[1].bn.running_mean)

    test_dls = [
        make_loader([0.0, 0.5, 1.0, 1.5], [0.0, 0.0, 0.0, 0.0]),
        make_loader([10.0, 10.5, 11.0, 11.5], [1.0, 1.0, 1.0, 1.0]),
    ]
    pooled_dl = make_loader([0.0, 10.0], [0.0, 1.0])

    _, _, _, y_pred, _, _ = evaluate_model_on_local_and_pooled_tests(
        models[0],
        test_dls,
        pooled_dl,
        mse_metric,
        evaluate_model_on_tests,
        return_pred=True,
        local_models=models,
    )

    with torch.no_grad():
        models[0].eval()
        models[1].eval()
        expected_0 = models[0](torch.tensor([[0.0], [0.5], [1.0], [1.5]])).numpy()
        expected_1 = models[1](torch.tensor([[10.0], [10.5], [11.0], [11.5]])).numpy()
        model_0_on_client_1 = models[0](
            torch.tensor([[10.0], [10.5], [11.0], [11.5]])
        ).numpy()

    np.testing.assert_allclose(y_pred["client_test_0"], expected_0)
    np.testing.assert_allclose(y_pred["client_test_1"], expected_1)
    # Local BatchNorm statistics matter: client 1 predictions from its own
    # model differ from those of client 0's model on the same inputs.
    assert not np.allclose(expected_1, model_0_on_client_1)
