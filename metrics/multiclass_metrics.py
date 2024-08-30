from typing import Optional
import torch
from torch import Tensor
from torchmetrics.classification import (
    ConfusionMatrix,MulticlassAccuracy,
    Accuracy,
    Precision,
    Recall,
)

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
class Precision_glass(MulticlassStatScores):
   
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
    
#---------------------------------------------------------------#
# Metrics to monitor predicitons of Gun shot
#---------------------------------------------------------------#
class Precision_gun(MulticlassStatScores):
   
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

#---------------------------------------------------------------#
# Metrics to monitor predicitons of Scream sound
#---------------------------------------------------------------#
class Precision_scream(MulticlassStatScores):
   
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

#---------------------------------------------------------------#
# Metrics to monitor more than one or none neuron active 
#---------------------------------------------------------------#
class Precision_wrongprediciton(MulticlassStatScores):
   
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

class ConfusionMatrixElements(NewMulticlassStatScore):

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

