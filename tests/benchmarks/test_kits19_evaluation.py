import copy
from collections import OrderedDict

import numpy as np
import pytest
import torch
from nnunet.training.data_augmentation.default_data_augmentation import (
    default_3D_augmentation_params,
)

from flamby.datasets.fed_kits19.dataset import Kits19Raw
from flamby.datasets.fed_kits19.dataset_creation_scripts.utils import transformations
from flamby.datasets.fed_kits19.metric import evaluate_dice_on_tests, metric


@pytest.fixture
def preserve_global_rng():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _validation_transform(patch_size):
    params = copy.deepcopy(default_3D_augmentation_params)
    params["patch_size_for_spatialtransform"] = np.array(patch_size)
    _, test_transform = transformations(np.array(patch_size), params)
    return test_transform


def _case_arrays(volume_shape, offset):
    grids = np.indices(volume_shape).astype(np.float32)
    data = grids[0] + 2 * grids[1] + 3 * grids[2] + offset
    seg = np.zeros(volume_shape, dtype=np.float32)
    seg[3:6, 4:7, 2:5] = 1
    seg[9:12, 8:11, 6:9] = 2
    return data, seg


def _write_case(tmp_path, name, data, seg):
    np.savez(tmp_path / f"{name}.npz", data=np.stack([data, seg]).astype(np.float32))
    class_locations = {
        int(label): np.argwhere(seg == label) for label in np.unique(seg) if label > 0
    }
    return OrderedDict(
        data_file=str(tmp_path / f"{name}.npz"),
        properties_file=str(tmp_path / f"{name}.pkl"),
        properties={"class_locations": class_locations},
    )


def _build_dataset(images_path, train_test, patch_size, transform):
    dataset = Kits19Raw.__new__(Kits19Raw)
    dataset.patch_size = np.array(patch_size)
    dataset.need_to_pad = np.zeros(3, dtype=int)
    dataset.pad_kwargs_data = OrderedDict()
    dataset.pad_mode = "constant"
    dataset.train_test = train_test
    dataset.images_path = images_path
    dataset.oversample_next_sample = 0
    dataset.tr_transform = transform
    dataset.test_transform = transform
    return dataset


class _OneHotLogitsModel(torch.nn.Module):
    def forward(self, x):
        return x * 10.0


def test_metric_handles_singleton_gt_channel_per_case():
    gt = torch.zeros((2, 1, 4, 5, 6), dtype=torch.long)
    gt[0, 0, 1:3, 1:3, 1:3] = 2
    gt[0, 0, 0:2, 3:5, 0:2] = 1
    gt[1, 0, 2:4, 0:2, 2:4] = 2
    gt[1, 0, 0:2, 0:2, 4:6] = 1
    perfect = gt.squeeze(1)

    score = metric(perfect, gt)

    assert score.ndim == 0
    assert torch.isclose(score, torch.tensor(1.0), atol=1e-6)
    with pytest.raises(ValueError):
        metric(perfect, gt[:, :, :3])


def test_evaluate_dice_averages_cases_not_batches():
    shape = (6, 6, 6)
    gt = torch.zeros((3, 1, *shape), dtype=torch.long)
    gt[:, 0, 1:3, 1:3, 1:3] = 2
    gt[:, 0, 4:6, 4:6, 1:3] = 1

    preds = gt.squeeze(1).clone()
    preds[1] = 0
    preds[2] = 0
    preds[2, 1:3, 1:3, 1:3] = 2

    expected = torch.tensor(11.0 / 18.0)

    inputs = torch.nn.functional.one_hot(preds, 3).permute(0, 4, 1, 2, 3).float()
    dataset = torch.utils.data.TensorDataset(inputs, gt)
    scores = {}
    for batch_size in (1, 2, 3):
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        )
        result = evaluate_dice_on_tests(
            _OneHotLogitsModel(), [loader], metric, use_gpu=False
        )
        scores[batch_size] = result["client_test_0"]

    for batch_size in (1, 2, 3):
        assert np.isclose(scores[batch_size], float(expected), atol=1e-6)


def test_test_getitem_is_fixed_per_case(tmp_path, preserve_global_rng):
    volume_shape = (26, 30, 22)
    patch_size = (12, 14, 10)
    names = ["case_%05d" % i for i in range(3)]
    images_path = OrderedDict()
    for i, name in enumerate(names):
        data, seg = _case_arrays(volume_shape, offset=100 * i)
        images_path[i] = _write_case(tmp_path, name, data, seg)
    transform = _validation_transform(patch_size)

    first = _build_dataset(images_path, "test", patch_size, transform)
    reordered = OrderedDict(
        [(0, images_path[2]), (1, images_path[0]), (2, images_path[1])]
    )
    second = _build_dataset(reordered, "test", patch_size, transform)

    np.random.seed(0)
    a = first[0]
    np.random.seed(12345)
    first.oversample_next_sample = 1
    b = first[0]
    c = second[1]
    d = second[0]
    e = first[2]

    for X, y in (a, b):
        assert X.shape == (1, *patch_size)
        assert y.shape == (1, *patch_size)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert torch.equal(a[0], c[0])
    assert torch.equal(a[1], c[1])
    assert torch.equal(d[0], e[0])
    assert torch.equal(d[1], e[1])
    assert torch.equal(a[0], first[0][0])

    before = np.random.get_state()
    first[0]
    after = np.random.get_state()
    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert first.oversample_next_sample == 1


def test_train_getitem_stays_stochastic_and_oversamples_foreground(
    tmp_path, preserve_global_rng
):
    volume_shape = (26, 30, 22)
    patch_size = (10, 12, 8)
    data, _ = _case_arrays(volume_shape, offset=0)
    seg = np.zeros(volume_shape, dtype=np.float32)
    seg[0:2, 0:2, 0:2] = 2
    images_path = OrderedDict([(0, _write_case(tmp_path, "case_00000", data, seg))])
    dataset = _build_dataset(
        images_path, "train", patch_size, _validation_transform(patch_size)
    )

    dataset.oversample_next_sample = 0
    np.random.seed(0)
    X0, _ = dataset[0]
    dataset.oversample_next_sample = 0
    np.random.seed(1)
    X1, _ = dataset[0]
    assert not torch.equal(X0, X1)
    assert dataset.oversample_next_sample == 1

    dataset.oversample_next_sample = 1
    _, y_foreground = dataset[0]
    assert (y_foreground > 0).any()
    assert dataset.oversample_next_sample == 0

    dataset.oversample_next_sample = 0
    dataset[0]
    assert dataset.oversample_next_sample == 1
