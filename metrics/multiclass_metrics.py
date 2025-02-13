from typing import Optional
import torch
from torch import Tensor
from torchmetrics.classification import (
    ConfusionMatrix,MulticlassAccuracy,
    Accuracy,
    Precision,
    Recall,
)
from thunder.audio.predictions import Predict
from torchmetrics.classification.stat_scores import BinaryStatScores
from torch import FloatTensor

# from torchmetrics.functional.classification.precision_recall import  _precision_recall_reduce
from torchmetrics.classification.stat_scores import MulticlassStatScores
from torchmetrics.functional.classification.precision_recall import  _precision_recall_reduce
from torchmetrics.functional.classification.stat_scores import (
    _multiclass_stat_scores_format,
    _multiclass_stat_scores_tensor_validation,
    _multiclass_stat_scores_update,
)
from thunder.audio.metrics.stat_scores import __torch2ts_scalar, __torch2ts_scalar_complement
from torchmetrics.utilities.compute import _safe_divide

def multiclassConfusionMatrix(pred, target):

    tp_glass = torch.sum((pred == 0) & (target == 0))
    fp_glass = torch.sum((pred == 0) & (target != 0))
    tn_glass = torch.sum((pred != 0) & (target != 0))
    fn_glass = torch.sum((pred != 0) & (target == 0))

    tp_gun = torch.sum((pred == 1) & (target == 1))
    fp_gun = torch.sum((pred == 1) & (target != 1))
    tn_gun = torch.sum((pred != 1) & (target != 1))
    fn_gun = torch.sum((pred != 1) & (target == 1))

    tp_scream = torch.sum((pred == 2) & (target == 2))
    fp_scream = torch.sum((pred == 2) & (target != 2))
    tn_scream = torch.sum((pred != 2) & (target != 2))
    fn_scream = torch.sum((pred != 2) & (target == 2))

    none_active = torch.sum(pred == 3)
    many_active_neurons = torch.sum(pred == 4)

    # import numpy as np
    # base_path = '/home/karlaburelo/Documents/RareSound/TemporalSaves/'
    # general_path = 'Peakloss_Karla/'
    # save_path = base_path + general_path 

    # pred_save = pred.cpu().numpy()
    # target_save = target.cpu().numpy()

    # np.save(save_path + 'pred',pred_save)
    # np.save(save_path + 'target',target_save)    

    return [tp_glass,fp_glass,tn_glass,fn_glass,
            tp_gun,fp_gun,tn_gun,fn_gun,
            tp_scream,fp_scream,tn_scream,fn_scream,
            none_active,many_active_neurons]

#---------------------------------------------------------------#
# Metrics to monitor predicitons of Background
#---------------------------------------------------------------#
# class Precision_background(MulticlassStatScores):
   
#     is_differentiable: bool = False
#     higher_is_better: Optional[bool] = True
#     full_state_update: bool = False

#     def update(self, preds: Tensor, target: Tensor) -> None:  # type: ignore

#         detailed_confmat_values = multiclassConfusionMatrix(preds, target)

#         tp_background,fp_background,tn_background,fn_background = detailed_confmat_values[:4]

#         tp = tp_background 
#         tn = tn_background 
#         fp = fp_background 
#         fn = fn_background 

#         self._update_state(tp, fp, tn, fn)

#     def compute(self) -> Tensor:
#         tp, fp, tn, fn = self._final_state()
#         return _precision_recall_reduce(
#             "precision", tp, fp, tn, fn, average="binary", multidim_average=self.multidim_average
#         )

# class FP_background(__torch2ts_scalar(Precision_background)):
#     """FP background"""
#     def compute(self) -> torch.Tensor:
#         return self.fp.float()[0]

# class TN_background(__torch2ts_scalar(Precision_background)):
#     """TN background"""
#     def compute(self) -> torch.Tensor:
#         return self.tn.float()[0]
    
# class FN_background(__torch2ts_scalar(Precision_background)):
#     """FN background"""
#     def compute(self) -> torch.Tensor:
#         return self.fn.float()[0]

# class TP_background(__torch2ts_scalar(Precision_background)):
#     """TP background"""
#     def compute(self) -> torch.Tensor:
#         return self.tp.float()[0]
    
#---------------------------------------------------------------#
# Metrics to monitor predicitons of Glass breaking
#---------------------------------------------------------------#
class Precision_glass(BinaryStatScores):
   
    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:  # type: ignore

        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        tp_glass,fp_glass,tn_glass,fn_glass = detailed_confmat_values[:4]

        tp = tp_glass 
        tn = tn_glass 
        fp = fp_glass 
        fn = fn_glass 

        self._update_state(tp, fp, tn, fn)

    def compute(self) -> Tensor:
        tp, fp, tn, fn = self._final_state()
        return _precision_recall_reduce(
            "precision", tp, fp, tn, fn, average="binary", multidim_average=self.multidim_average
        )

class FP_glass(__torch2ts_scalar(Precision_glass)):
    """FP glass"""
    def compute(self) -> torch.Tensor:
        return self.fp.float()[0]

class TN_glass(__torch2ts_scalar(Precision_glass)):
    """TN glass"""
    def compute(self) -> torch.Tensor:
        return self.tn.float()[0]
    
class FN_glass(__torch2ts_scalar(Precision_glass)):
    """FN glass"""
    def compute(self) -> torch.Tensor:
        return self.fn.float()[0]

class TP_glass(__torch2ts_scalar(Precision_glass)):
    """TP glass"""
    def compute(self) -> torch.Tensor:
        return self.tp.float()[0]

class FPR_glass(__torch2ts_scalar(Precision_glass)):
    """ False positive rate for glass samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        FPR = _safe_divide(self.fp, self.tn + self.fp)
        return FPR.float()   
    
class TPR_glass(__torch2ts_scalar(Precision_glass)):
    """ True positive rate for glass samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        return TPR.float()
#---------------------------------------------------------------#
# Metrics to monitor predicitons of Gun shot
#---------------------------------------------------------------#
class Precision_gun(BinaryStatScores):
   
    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:  # type: ignore

        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        tp_gun,fp_gun,tn_gun,fn_gun = detailed_confmat_values[4:8]

        tp = tp_gun 
        tn = tn_gun 
        fp = fp_gun 
        fn = fn_gun 

        self._update_state(tp, fp, tn, fn)

    def compute(self) -> Tensor:
        tp, fp, tn, fn = self._final_state()
        return _precision_recall_reduce(
            "precision", tp, fp, tn, fn, average="binary", multidim_average=self.multidim_average
        )

class FP_gun(__torch2ts_scalar(Precision_gun)):
    """FP gun"""
    def compute(self) -> torch.Tensor:
        return self.fp.float()[0]

class TN_gun(__torch2ts_scalar(Precision_gun)):
    """TN gun"""
    def compute(self) -> torch.Tensor:
        return self.tn.float()[0]
    
class FN_gun(__torch2ts_scalar(Precision_gun)):
    """FN gun"""
    def compute(self) -> torch.Tensor:
        return self.fn.float()[0]

class TP_gun(__torch2ts_scalar(Precision_gun)):
    """TP gun"""
    def compute(self) -> torch.Tensor:
        return self.tp.float()[0]

class FPR_gun(__torch2ts_scalar(Precision_gun)):
    """ False positive rate for gun samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        FPR = _safe_divide(self.fp, self.tn + self.fp)
        return FPR.float()   
    
class TPR_gun(__torch2ts_scalar(Precision_gun)):
    """ True positive rate for gun samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        return TPR.float()
#---------------------------------------------------------------#
# Metrics to monitor predicitons of Scream sound
#---------------------------------------------------------------#
class Precision_scream(BinaryStatScores):
   
    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:  # type: ignore

        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        tp_scream,fp_scream,tn_scream,fn_scream = detailed_confmat_values[8:12]

        tp = tp_scream 
        tn = tn_scream 
        fp = fp_scream 
        fn = fn_scream 

        self._update_state(tp, fp, tn, fn)

    def compute(self) -> Tensor:
        tp, fp, tn, fn = self._final_state()
        return _precision_recall_reduce(
            "precision", tp, fp, tn, fn, average="binary", multidim_average=self.multidim_average
        )

class FP_scream(__torch2ts_scalar(Precision_scream)):
    """FP scream"""
    def compute(self) -> torch.Tensor:
        return self.fp.float()[0]

class TN_scream(__torch2ts_scalar(Precision_scream)):
    """TN scream"""
    def compute(self) -> torch.Tensor:
        return self.tn.float()[0]
    
class FN_scream(__torch2ts_scalar(Precision_scream)):
    """FN scream"""
    def compute(self) -> torch.Tensor:
        return self.fn.float()[0]

class TP_scream(__torch2ts_scalar(Precision_scream)):
    """TP scream"""
    def compute(self) -> torch.Tensor:
        return self.tp.float()[0]

class FPR_scream(__torch2ts_scalar(Precision_scream)):
    """ False positive rate for scream samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        FPR = _safe_divide(self.fp, self.tn + self.fp)
        return FPR.float()   
    
class TPR_scream(__torch2ts_scalar(Precision_scream)):
    """ True positive rate for scream samples: FP / (TN + FP)"""
    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        return TPR.float()
#---------------------------------------------------------------#
# Metrics to monitor more than one or none neuron active 
#---------------------------------------------------------------#
class Precision_wrongprediciton(BinaryStatScores):
   
    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:  # type: ignore

        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        none_active,many_active_neurons = detailed_confmat_values[12:16]

        tp = 0 
        tn = 0 
        fp = many_active_neurons 
        fn = none_active 

        self._update_state(tp, fp, tn, fn)

    def compute(self) -> Tensor:
        tp, fp, tn, fn = self._final_state()
        return _precision_recall_reduce(
            "precision", tp, fp, tn, fn, average="binary", multidim_average=self.multidim_average
        )

class NoneActivePred(__torch2ts_scalar(Precision_wrongprediciton)):
    """FP scream"""
    def compute(self) -> torch.Tensor:
        return self.fn.float()[0]

class MoreThanOneActivePred(__torch2ts_scalar(Precision_wrongprediciton)):
    """FP scream"""
    def compute(self) -> torch.Tensor:
        return self.fp.float()[0]


#---------------------------------------------------------------#
# Metrics for multiclass accuracy
#---------------------------------------------------------------#

class NewMulticlassStatScore(MulticlassStatScores):

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:
        """Update state with predictions and targets."""
        # Change targets

        if self.validate_args:
            _multiclass_stat_scores_tensor_validation(
                preds, target, self.num_classes, self.multidim_average, self.ignore_index
            )
        preds, target = _multiclass_stat_scores_format(preds, target, self.top_k)
        tp, fp, tn, fn = _multiclass_stat_scores_update(
            preds, target, self.num_classes, self.top_k, self.average, self.multidim_average, self.ignore_index
        )
        self._update_state(tp, fp, tn, fn)

class MulticlassAccuracy(MulticlassAccuracy):
    """Multiclass accuracy"""

class ConfusionMatrixElements(BinaryStatScores):

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = False

    def update(self, preds: Tensor, target: Tensor) -> None:  
        detailed_confmat_values = multiclassConfusionMatrix(preds, target)

        tp_glass,fp_glass,tn_glass,fn_glass = detailed_confmat_values[:4]
        tp_gun,fp_gun,tn_gun,fn_gun = detailed_confmat_values[4:8]
        tp_scream,fp_scream,tn_scream,fn_scream = detailed_confmat_values[8:12]

        tp = tp_glass + tp_gun + tp_scream
        tn = tn_glass + tn_gun + tn_scream
        fp = fp_glass + fp_gun + fp_scream
        fn = fn_glass + fn_gun + fn_scream

        # import numpy as np
        # base_path = '/home/karlaburelo/Documents/Baby-cry-project/model_comparison/'
        # general_path = 'Synnet_v03/new_afesim_dt_change/rockpool_model/ConfMatrix/Basic_test/test_3sec/max_AUC_model/'
        # save_path = base_path + general_path 

        # base_path = '/home/karlaburelo/Documents/Baby-cry-project/dataset_v3_analysis/test_synnet/'
        # save_path = base_path + 'synnetv03/'
        # np_tp = tp.cpu().numpy()
        # np_tn = tn.cpu().numpy()
        # np_fp = fp.cpu().numpy()
        # np_fn = fn.cpu().numpy()

        # np.save(save_path + 'tp' ,np_tp)
        # np.save(save_path + 'tn' ,np_tn)
        # np.save(save_path + 'fp' ,np_fp)
        # np.save(save_path + 'fn' ,np_fn)

        self._update_state(tp, fp, tn, fn)

#---------------------------------------------------------------#
# Rate metrics
#---------------------------------------------------------------#
class TPR(__torch2ts_scalar(ConfusionMatrixElements)):
    """ True positive rate: TP / (TP + FN)"""
    def compute(self) -> torch.Tensor:
        TPR = _safe_divide(self.tp, self.tp + self.fn)
        return TPR.float()

class FPR(__torch2ts_scalar(ConfusionMatrixElements)):
    """ False positive rate: FP / (TN + FP)"""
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
            (sig_length, batch_size, len(self.monitored_thresholds)))

        for th, threshold in enumerate(self.monitored_thresholds):
            spikes = (signal >= threshold) * 1.0
            for sec in range(sig_length):
                start = sec * self.steps_per_sec.type(torch.int).item()
                end = start + self.steps_per_sec.type(torch.int).item()
                current_spikes = spikes[:, start:end, :]
                spike_sum = torch.sum(current_spikes, dim=1)  # batch_size x n_classe
                
                multithreshold_prediction[sec,:,th] = torch.clamp(spike_sum, 0, 1).squeeze()

        return multithreshold_prediction  # batch_size x monitored_threhsolds
