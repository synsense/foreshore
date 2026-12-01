import torch
from torch import Tensor
from typing import Optional
from torch import FloatTensor

from foreshore.train.predictions import Predict
from torchmetrics.utilities.compute import _safe_divide
from .stat_scores import __torch2ts_scalar
from torchmetrics.classification.stat_scores import BinaryStatScores
from torchmetrics.classification.stat_scores import MulticlassStatScores
from torchmetrics.functional.classification.stat_scores import (
    _multiclass_stat_scores_format,
    _multiclass_stat_scores_tensor_validation,
    _multiclass_stat_scores_update,
)


# ---------------------------------------------------------------#
# Create or modify confussion matrix
# ---------------------------------------------------------------#
def multiclassConfusionMatrix(pred, target):

    tp_classA = torch.sum((pred == 0) & (target == 0))
    fp_classA = torch.sum((pred == 0) & (target != 0))
    tn_classA = torch.sum((pred != 0) & (target != 0))
    fn_classA = torch.sum((pred != 0) & (target == 0))

    tp_classB = torch.sum((pred == 1) & (target == 1))
    fp_classB = torch.sum((pred == 1) & (target != 1))
    tn_classB = torch.sum((pred != 1) & (target != 1))
    fn_classB = torch.sum((pred != 1) & (target == 1))

    tp_classC = torch.sum((pred == 2) & (target == 2))
    fp_classC = torch.sum((pred == 2) & (target != 2))
    tn_classC = torch.sum((pred != 2) & (target != 2))
    fn_classC = torch.sum((pred != 2) & (target == 2))

    none_active = torch.sum(pred == 3)
    many_active_neurons = torch.sum(pred == 4)

    return [
        tp_classA,
        fp_classA,
        tn_classA,
        fn_classA,
        tp_classB,
        fp_classB,
        tn_classB,
        fn_classB,
        tp_classC,
        fp_classC,
        tn_classC,
        fn_classC,
        none_active,
        many_active_neurons,
    ]


class ConfusionMatrixElements(BinaryStatScores):

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:
        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        tp_classA, fp_classA, tn_classA, fn_classA = detailed_confmat_values[:4]
        tp_classB, fp_classB, tn_classB, fn_classB = detailed_confmat_values[4:8]
        tp_classC, fp_classC, tn_classC, fn_classC = detailed_confmat_values[8:12]

        tp = tp_classA + tp_classB + tp_classC
        tn = tn_classA + tn_classB + tn_classC
        fp = fp_classA + fp_classB + fp_classC
        fn = fn_classA + fn_classB + fn_classC

        self._update_state(tp, fp, tn, fn)


# ---------------------------------------------------------------#
# Metrics for multiclass accuracy
# ---------------------------------------------------------------#


class NewMulticlassStatScore(MulticlassStatScores):

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update state with predictions and targets."""
        # Change targets

        if self.validate_args:
            _multiclass_stat_scores_tensor_validation(
                preds,
                target,
                self.num_classes,
                self.multidim_average,
                self.ignore_index,
            )
        preds, target = _multiclass_stat_scores_format(preds, target, self.top_k)
        tp, fp, tn, fn = _multiclass_stat_scores_update(
            preds,
            target,
            self.num_classes,
            self.top_k,
            self.average,
            self.multidim_average,
            self.ignore_index,
        )
        self._update_state(tp, fp, tn, fn)


# ---------------------------------------------------------------#
# Rate metrics
# ---------------------------------------------------------------#
class TPR(__torch2ts_scalar(ConfusionMatrixElements)):
    """True positive rate: TP / (TP + FN)"""

    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        return TPR.float()


class FPR(__torch2ts_scalar(ConfusionMatrixElements)):
    """False positive rate: FP / (TN + FP)"""

    def compute(self) -> torch.Tensor:
        FPR = _safe_divide(self.fp, self.tn + self.fp)
        return FPR.float()


class BinaryMultiThresholdMultilabelPrediction(Predict):
    """Computes the binary classification decision of the network over the entire sample. I.e. the
    output is a single decision without time dimension, by applying multiple thresholds.
    This class can only be used when the signal is a membrane potential.

    1 : if neuron fires at least once
    0 : if the neuron is silent.
    """

    def __init__(self, dt, monitored_thresholds):
        self.dt = dt
        self.monitored_thresholds = monitored_thresholds

    def __call__(self, signal: FloatTensor) -> FloatTensor:
        """Computes the prediction.

        Args:
            signal (FloatTensor): continuous time series (usually Vmem). dim : (batch_size, n_time_steps, 1)
        Kwargs:
            monitored_threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

        Returns:
            FloatTensor: Binary prediction results [0., 1., 0., ...] dim : (batch_size, )
        """
        assert [2] == 1

        batch_size = signal.size()[0]
        self.n_time_steps = torch.tensor(signal.size()[1])
        self.steps_per_sec = torch.tensor(1 / self.dt)
        sig_length = int(_safe_divide(self.n_time_steps, self.steps_per_sec))
        multithreshold_prediction = torch.zeros(
            (sig_length, batch_size, len(self.monitored_thresholds))
        )

        for th, threshold in enumerate(self.monitored_thresholds):
            spikes = (signal >= threshold) * 1.0
            for sec in range(sig_length):
                start = sec * self.steps_per_sec.type(torch.int).item()
                end = start + self.steps_per_sec.type(torch.int).item()
                current_spikes = spikes[:, start:end, :]
                spike_sum = torch.sum(current_spikes, dim=1)  # batch_size x n_classe

                multithreshold_prediction[sec, :, th] = torch.clamp(
                    spike_sum, 0, 1
                ).squeeze()

        return multithreshold_prediction  # batch_size x monitored_threhsolds
