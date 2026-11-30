import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def softmax_helper(x):
    """This function computes the softmax using torch functionnal on the 1-axis.

    Parameters
    ----------
    x : torch.Tensor
        The input.

    Returns
    -------
    torch.Tensor
        Output
    """
    return F.softmax(x, 1)


def Dice_coef(output, target, eps=1e-5):  # dice score used for evaluation
    target = target.float()
    num = 2 * (output * target).sum()
    den = output.sum() + target.sum() + eps
    return num / den, den, num


def metric(predictions, gt):
    """Compute the mean per-case Dice score of a batch.

    Each case is scored independently, then the case scores are averaged, so the
    result does not depend on how cases are grouped into batches. The Dice score
    of a case is the average of the tumor+kidney Dice (>0) and the tumor Dice
    (==2). Predictions are expected to be batched label maps of shape
    (B, D, H, W); the ground truth may keep a singleton channel, (B, 1, D, H, W).

    Parameters
    ----------
    predictions : torch.Tensor
        Label maps with shape (B, D, H, W).
    gt : torch.Tensor
        Ground truth with shape (B, D, H, W) or (B, 1, D, H, W).

    Returns
    -------
    torch.Tensor
        Scalar tensor with the mean per-case Dice score.
    """
    if gt.shape != predictions.shape:
        is_singleton_channel = (
            gt.ndim == predictions.ndim + 1
            and gt.shape[0] == predictions.shape[0]
            and gt.shape[1] == 1
            and gt.shape[2:] == predictions.shape[1:]
        )
        if not is_singleton_channel:
            raise ValueError(
                "predictions and gt must have the same shape, optionally with a "
                f"singleton gt channel, got {tuple(predictions.shape)} and "
                f"{tuple(gt.shape)}."
            )
        gt = gt.squeeze(1)

    gt = gt.float()
    predictions = predictions.float()

    case_dices = []
    for case in range(predictions.shape[0]):
        case_predictions = predictions[case]
        case_gt = gt[case]
        # Compute tumor+kidney Dice >0 (1+2)
        tk_dice, denom, num = Dice_coef(
            torch.gt(case_predictions, 0).float(), torch.gt(case_gt, 0).float()
        )
        tu_dice, denom, num = Dice_coef(
            (case_predictions == 2).float(), (case_gt == 2).float()
        )
        case_dices.append((tk_dice + tu_dice) / 2)

    return torch.stack(case_dices).mean()


def evaluate_dice_on_tests(model, test_dataloaders, metric, use_gpu=True):

    """This function takes a pytorch model and evaluate it on a list of\
    dataloaders using the provided metric function.
    Parameters
    ----------
    model: torch.nn.Module,
        A trained model that can forward the test_dataloaders outputs
    test_dataloaders: List[torch.utils.data.DataLoader]
        A list of torch dataloaders
    metric: callable,
        A function with the following signature:\
            (y_true: np.ndarray, y_pred: np.ndarray) -> scalar
    use_gpu: bool, optional,
        Whether or not to perform computations on GPU if available. \
        Defaults to True.
#     Returns
#     -------
#     dict
#         A dictionnary with keys client_test_{0} to \
#         client_test_{len(test_dataloaders) - 1} and associated scalar metrics \
#         as leaves.
#     """
    results_dict = {}
    if torch.cuda.is_available() and use_gpu:
        model = model.cuda()
    model.eval()
    with torch.inference_mode():
        for i in tqdm(range(len(test_dataloaders))):
            dice_sum = 0.0
            n_cases = 0
            test_dataloader_iterator = iter(test_dataloaders[i])
            for (X, y) in test_dataloader_iterator:
                if torch.cuda.is_available() and use_gpu:
                    X = X.cuda()
                    y = y.cuda()
                y_pred = model(X).detach().cpu()
                preds_softmax = softmax_helper(y_pred)
                preds = preds_softmax.argmax(1)
                y = y.detach().cpu()
                dice_score = metric(preds, y)
                # metric averages the cases of the batch, weight it back by the
                # number of cases so that the result is a per-case mean.
                dice_sum += float(dice_score) * preds.shape[0]
                n_cases += preds.shape[0]
            results_dict[f"client_test_{i}"] = np.float32(
                dice_sum / n_cases if n_cases else np.nan
            )
    return results_dict
