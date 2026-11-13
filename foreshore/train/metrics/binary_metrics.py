import torch
from torch import Tensor, FloatTensor
from typing import Optional
from torchmetrics.utilities.compute import _safe_divide
from metrics.stat_scores import __torch2ts_scalar
from torchmetrics.classification.stat_scores import BinaryStatScores


class Predict:
    def __call__(self, signal: FloatTensor) -> FloatTensor:
        pass


# ---------------------------------------------------------------#
# Create or modify confussion matrix
# ---------------------------------------------------------------#
def binaryConfusionMatrix(pred, target):

    tp = torch.sum((pred == 1) & (target == 1))
    fn = torch.sum((pred == 0) & (target == 1))
    fp = torch.sum((pred == 1) & (target == 0))
    tn = torch.sum((pred == 0) & (target == 0))

    return tp, fn, fp, tn


class ConfusionMatrixElements(BinaryStatScores):

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:
        tp, fn, fp, tn = binaryConfusionMatrix(preds, target)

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


# ---------------------------------------------------------------#
# Balanced accuracy metrics
# ---------------------------------------------------------------#
class BalancedAccuracy(__torch2ts_scalar(ConfusionMatrixElements)):
    """(TPR + TNR) / 2"""

    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        TNR = _safe_divide(self.tn, self.tn + self.fp)
        balanced_accuracy = (TPR + TNR) / 2
        return balanced_accuracy.float()
