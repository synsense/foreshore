import torch
import numpy as np
from typing import List, Tuple
from torch import FloatTensor
import matplotlib.pyplot as plt
from thunder.audio.predictions import Predict
from torchmetrics.metric import Metric
from thunder.vision.metrics.non_scalar_metrics import BaseNonScalarMetric
from torchmetrics import ConfusionMatrix as ConfusionMatrix_
from metrics.multiclass_metrics import (
    FPR, TPR,
    FPR_glass, TPR_glass, FPR_gun, TPR_gun, FPR_scream, TPR_scream
)

class TableResults(BaseNonScalarMetric):
    """Implementation for a figure showing the confusion matrix with permormance metrics results 

    Args:
        stage: Whether to `accumulate` and `execute` in (`train`, `valid` and `test`).
        execute_per: Whether to `execute` per (`epoch` or `step`)
        threshold_out: the threshold that will be used for the precition
        predictor: the class that will be used to predict the preds 
        class_names: A list of strings to be displayed on the plot.
        num_extra_classes: Number of extra classes included in the prediciton. For exmaple an extra class is included to track when multiple neurons spike at the same rate.
        task: What type of task to be passed to torchmetrics in (`binary`, `multiclass`, `multilabel`). Defaults to "multiclass"
        figsize: The size of the figure to be logged passed to mlxtend, defaults to (8, 6)
        **kwargs: Passed to `torchmetrics.ConfusionMatrix`

    Examples:
        Here is an example config::
            model:
              non_scalar_metrics:
                confusion_matrix:
                  class_path: metrics.TableResults
                  init_args:
                    stage: valid
                    execute_per: epoch
                    class_names:
                      - c01
                      - c02
                      - c03
                      - c04
    """

    def __init__(
        self,
        stage: str,
        execute_per: str,
        class_names: List[str],
        num_extra_classes: int = 0,
        task: str = "multiclass",
        figsize: Tuple[int, int] = (12, 5),
        **kwargs,
    ):
        """Initializing the metrics for the TableResults.
        We first initialize the confussion matrix elements:
        True Positives (TP),
        True Negatives (TN), 
        False Positives (FP), 
        False Negatives (FN)

        Then we initilize the metrics that are currently used for measuring performance:
        Miss rate
        False Positive rate (FPR)
        Balanced Accuracy

        For the metrics calculation, we will use the non-scalar-metric 'MultiThresholdMetric',
        but using a single threhsold instead of a list of threhsold for the variable 'monitored_thresholds'
        """

        super().__init__(stage=stage, execute_per=execute_per)
        self.class_names = class_names
        self.figsize = figsize
        self.n_classes = len(class_names)
        self.num_extra_classes = num_extra_classes
        self.confusion_matrix = ConfusionMatrix_(
            task=task, num_classes=self.n_classes, **kwargs
        )

    def calculate_TN(self,matrix,i):
        sum_elements = 0
        for j in range(matrix.shape[0]):
            for k in range(matrix.shape[0]):
                if i != j and i != k:
                    sum_elements += matrix[j,k]
        return sum_elements

    def accumulate(self, preds: torch.Tensor, target: torch.Tensor, **kwargs):
        """Accumulate method of TableResults.
        Args:
            preds: Predictions
            target: Targets
            **kwargs: Additional parameters in the base class.
        """
        self.confusion_matrix.to(preds.device)
        self.confusion_matrix.update(preds, target)

    def execute(self, module: "ThunderModule"):
        """Execute method of ROC.
        For each of the initialized metric, we call the execute of the class MultiThresholdMetric.
        Additionally, we create a figure containing the results
        Confussion matrix: displays the TN, FP, TN, and FN elements
        Performance metrics: displays the most relevant metrics for testing (MissRate, BalancedAccuracy and FPR)

        Args:
            module (ThunderModule):
                ThunderModule whose logger to hijack and add a figure.
        """
        # Compute the confusion matrix
        confmat = self.confusion_matrix.compute()

        # Initialize the metrics table that will contain Accuracy, MissRate and FPR
        metrics_table = torch.zeros(self.n_classes*3).reshape(self.n_classes,3)
        TP = torch.zeros(self.n_classes)
        TN = torch.zeros(self.n_classes)
        FP = torch.zeros(self.n_classes)
        FN = torch.zeros(self.n_classes)

        # Calculate TP, TN, FP and FN
        for i in range(confmat.shape[0]):
            TP[i] = confmat[i,i]
            TN[i] = self.calculate_TN(confmat,i)
            FP[i] = torch.sum(confmat[:,i]) - confmat[i,i]
            FN[i] = torch.sum(confmat[i,:]) - confmat[i,i]

        # Calculate metrics
        Accuracy = (TP + TN)/(TP+TN+FP+FN)
        MissRate = FN/(TP+FN)
        FPR = FP/(TN+FP) 

        # Add values to metrics table
        metrics_table[:,0] = Accuracy
        metrics_table[:,1] = MissRate
        metrics_table[:,2] = FPR
        metrics_table =  metrics_table.numpy()[:-self.num_extra_classes,:]

        # Save the run id to log it later to MlFlow
        run_id = module.logger._run_id
        
        label_metrics_table = ['Accuracy [%]','Miss rate [%]','FPR [%]']

        # ====================================================#
        # Figure
        # ====================================================#
        # Initialize figure
        figure_size = self.figsize
        # Font sizes 
        fig_label_size = 12

        fig_columns = 2
        fig_rows = 1
        figure, axs = plt.subplots(fig_rows,
                                fig_columns,
                                figsize=figure_size,
                                facecolor='white')


        #-----------------------------------------------------#
        # Confusion matrix
        #-----------------------------------------------------#
        confmat_flipped = torch.flipud(confmat)
        confmat_flipped = confmat_flipped.cpu()
        heatmap = axs[0].pcolor(confmat_flipped, 
                            cmap = 'gray_r', 
                            edgecolors = 'k',
                            vmin = 0, vmax=0)


        # Add metric name, total cound and percentage of samples
        for x in range(confmat_flipped.shape[1]):
            for y in range(confmat_flipped.shape[0]):
                axs[0].text(y + 0.5, x + 0.5, 
                        f'{confmat_flipped[x,y]} \n',
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize = fig_label_size)

        # Titles and axis labels    
        axs[0].set_title('Confusion matrix', fontsize = fig_label_size + 2)
        axs[0].set_ylabel('True class', fontsize = fig_label_size + 2)
        axs[0].set_xlabel('Predicted class', fontsize = fig_label_size + 2)

        # Tick paramters
        # -range
        axs[0].set_yticks(torch.arange(0,len(self.class_names),1) + 0.5)
        axs[0].set_xticks(torch.arange(0,len(self.class_names),1) + 0.5)
        # -label
        plot_labels = [item.get_text() for item in axs[0].get_xticklabels()]
        plot_labels = self.class_names
        # -location
        axs[0].set_yticklabels(plot_labels[::-1])
        axs[0].set_xticklabels(plot_labels, rotation=45, ha='right')


        #-----------------------------------------------------#
        # Metric table
        #-----------------------------------------------------#
        # Plot bars and create text labels for the table
        cell_text = []
        for row in range(len(metrics_table)):
            metric = []
            for value in metrics_table[row,:]:  
                metric.append(np.around(value*100, decimals = 2))
            cell_text.append(metric)

        # Add a table at the bottom of the axes
        the_table = axs[1].table(cellText=cell_text,
                                rowLabels=self.class_names[:-self.num_extra_classes],
                                colLabels=label_metrics_table,
                                bbox = (0, 0.2,1, 0.7),
                                fontsize = fig_label_size,
                                )

        the_table.auto_set_font_size(False)
        the_table.set_fontsize(fig_label_size-2)
        # Titles and axis labels    
        axs[1].set_title('Performance metrics', fontsize = fig_label_size + 2)

        # Limits
        axs[1].set_xlim(0,1)
        axs[1].set_ylim(0,1)
        # Hide frames
        axs[1].spines['top'].set_visible(False)
        axs[1].spines['bottom'].set_visible(False)
        axs[1].spines['right'].set_visible(False)
        axs[1].spines['left'].set_visible(False)

        # Hide ticks
        axs[1].tick_params(axis = 'both',bottom=False,left=False,labelbottom=False,labelleft=False)
        figure.tight_layout()
        
        # log figure
        if self.execute_per ==  'step':
            step_name = '%04d' %module.global_step
        elif self.execute_per ==  'epoch':
            step_name = '%04d' %module.current_epoch
        module.logger.experiment.log_figure(figure = figure , artifact_file = f"./{self.stage}/Figures/TableResults_{step_name}.png", run_id=run_id) 
        
        # Calculate AUC 

    def reset(self):
        """Reset method of TableResults """
        self.confusion_matrix.reset()

class MultiThresholdMetric(BaseNonScalarMetric):
    """General implementation for a non-scalar metric using multiple thresholds

    Args:
        stage: Whether to `accumulate` and `execute` in (`train`, `valid` and `test`).
        execute_per: Whether to `execute` per (`epoch` or `step`)
        monitored_thresholds: the thresholds that will be used for the multi-precition
        predictor: the class that will be used to predict the preds 
        metric: the metric to be calculated
    """

    def __init__(
        self,
        stage: str,
        execute_per: str,
        monitored_thresholds: list,
        metric_name: str,
        predictor: Predict,
        metric: Metric,
        **kwargs,
    ):
        super().__init__(stage=stage, execute_per=execute_per)
        self.monitored_thresholds = monitored_thresholds
        self.metric_name = metric_name
        self.predictor = predictor
        self.metric = metric
        self.create_metric_monitor(self.metric)
            
    def create_metric_monitor(self, metric):
        multi_threshold_metric = dict()
        # Initialize the metric object for each threhsold and add the threhsold to the metric name
        for th, threshold in enumerate(self.monitored_thresholds):
            th_name = str(threshold)
            th_name = th_name.replace('.','')
            multi_threshold_metric[f"{self.metric_name}_th{th_name}"] = metric.clone()
        self.multi_threshold_metric = multi_threshold_metric

    def accumulate(self, output: FloatTensor, target: torch.Tensor, **kwargs):
        """Accumulate method of MultiThresholdMetric.
        For each threshold in monitored_thresholds, the predictor will be called.
        The metric with the corresponded threshold, is updated with the returned prediciton
        For example, when calculating TN fo threshold 0.9, the dictionary containing the TN for threhsold 
        0.9: self.multi_threshold_metric["TN_th09"] will be updated with the prediction in multi_threshold_prediction
        that correspond to threhsolds 0.9

        Args:
            output: Output of the module, usually vmem
            target: Targets
            **kwargs: Additional parameters in the base class.
        """
        # We now calculate the prediction based on each of the monitored thresholds
        multi_threshold_prediction = self.predictor(output)
        for th, threshold in enumerate(self.monitored_thresholds):
            th_name = str(threshold)
            th_name = th_name.replace('.','')
            # Calculate prediction and send it to the correct device
            preds = multi_threshold_prediction[:,:,th].to(target.device)
            # Send the metric to the correct device and update predictions and targets
            self.multi_threshold_metric[f"{self.metric_name}_th{th_name}"].to(target.device).update(preds, target)


    def execute(self, module: "ThunderModule"):
        """Execute method of MultiThresholdMetric.

        Args:
            module (ThunderModule):
                ThunderModule whose logger to hijack and add a figure.
        """
        metric_monitor = torch.zeros(len(self.monitored_thresholds))
        for th, threshold in enumerate(self.monitored_thresholds):
            th_name = str(threshold)
            th_name = th_name.replace('.','')
            metric_monitor[th] = self.multi_threshold_metric[f"{self.metric_name}_th{th_name}"].compute()
            #module.logger.experiment.log_metric(f"{self.metric_name}_th{th_name}", metric_monitor[th])

        return metric_monitor

    def reset(self):
        """Reset method of MultiThresholdMetric."""
        for _, threshold in enumerate(self.monitored_thresholds):
            th_name = str(threshold)
            th_name = th_name.replace('.','')
            self.multi_threshold_metric[f"{self.metric_name}_th{th_name}"].reset()

class ROC(BaseNonScalarMetric):
    """Implementation for ROC curve

    Args:
        stage: Whether to `accumulate` and `execute` in (`train`, `valid` and `test`).
        execute_per: Whether to `execute` per (`epoch` or `step`)
        monitored_thresholds: the thresholds that will be used for the multi-precition
        predictor: the class that will be used to predict the preds 
    """

    def __init__(
        self,
        stage: str,
        execute_per: str,
        monitored_thresholds: list,
        predictor: Predict,
        **kwargs,
    ):
        super().__init__(stage=stage, execute_per=execute_per)
        self.monitored_thresholds = monitored_thresholds
        self.predictor = predictor
        self.FPR_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'FPR',
                                                predictor = self.predictor,
                                                metric = FPR())
        self.TPR_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'TPR',
                                                predictor = self.predictor,
                                                metric = TPR())
        
        self.FPR_glass_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'FPRglass',
                                                predictor = self.predictor,
                                                metric = FPR_glass())
        self.TPR_glass_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'TPRglass',
                                                predictor = self.predictor,
                                                metric = TPR_glass())

        self.FPR_gun_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'FPRgun',
                                                predictor = self.predictor,
                                                metric = FPR_gun())
        self.TPR_gun_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'TPRgun',
                                                predictor = self.predictor,
                                                metric = TPR_gun())

        self.FPR_scream_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'FPRscream',
                                                predictor = self.predictor,
                                                metric = FPR_scream())
        self.TPR_scream_calculator = MultiThresholdMetric(stage = self.stage,
                                                execute_per = self.execute_per,
                                                monitored_thresholds = self.monitored_thresholds,
                                                metric_name = 'TPRscream',
                                                predictor = self.predictor,
                                                metric = TPR_scream())


    def accumulate(self, output: FloatTensor, target: torch.Tensor, **kwargs):
        """Accumulate method of ROC.
        For each of the initialized metrics: TPR_calculator, FPR_talk_calculator, FPR_cat_calculator,
        and FPR_calculator, we call the accumulate of the class MultiThresholdMetric

        Args:
            output: Output of the module, usually vmem
            target: Targets
            **kwargs: Additional parameters in the base class.
        """
        self.FPR_calculator.accumulate(output=output, target=target)
        self.TPR_calculator.accumulate(output=output, target=target)
        self.FPR_glass_calculator.accumulate(output=output, target=target)
        self.TPR_glass_calculator.accumulate(output=output, target=target)       
        self.FPR_gun_calculator.accumulate(output=output, target=target)
        self.TPR_gun_calculator.accumulate(output=output, target=target)
        self.FPR_scream_calculator.accumulate(output=output, target=target)
        self.TPR_scream_calculator.accumulate(output=output, target=target)


    def execute(self, module: "ThunderModule"):
        """Execute method of ROC.
        For each of the initialized metrics: TPR_calculator, FPR_talk_calculator, FPR_cat_calculator,
        and FPR_calculator, we call the execute of the class MultiThresholdMetric.
        Additionally, we create a figure containing the ROC curve for each case:
        ROC curve general: using TPR_monitor and FPR_monitor
        ROC curve cat samples: using TPR_monitor and FPR_cat_monitor
        ROC curve talk samples: using TPR_monitor and FPR_talk_monitor

        Args:
            module (ThunderModule):
                ThunderModule whose logger to hijack and add a figure.
        """
        run_id = module.logger._run_id
        FPR_monitor = self.FPR_calculator.execute(module = module)
        TPR_monitor = self.TPR_calculator.execute(module = module)
        FPR_glass_monitor = self.FPR_glass_calculator.execute(module = module)
        TPR_glass_monitor = self.TPR_glass_calculator.execute(module = module)
        FPR_gun_monitor = self.FPR_gun_calculator.execute(module = module)
        TPR_gun_monitor = self.TPR_gun_calculator.execute(module = module)
        FPR_scream_monitor = self.FPR_scream_calculator.execute(module = module)
        TPR_scream_monitor = self.TPR_scream_calculator.execute(module = module)

        # Use FPR and TPR to make the ROC curve and pass it to the logger

        #Save values for plotting ROC curve
        # import numpy as np
        # base_path = '/home/karlaburelo/Documents/RareSound/ROC_curve/'
        # general_path = '8f654c3751c549fc81d900840ed11829/'
        # save_path = base_path + general_path 

        # np_FPR_monitor = FPR_monitor.cpu().numpy()
        # np_TPR_monitor = TPR_monitor.cpu().numpy()
        # np_FPR_glass_monitor = FPR_glass_monitor.cpu().numpy()
        # np_TPR_glass_monitor = TPR_glass_monitor.cpu().numpy()
        # np_FPR_gun_monitor = FPR_gun_monitor.cpu().numpy()
        # np_TPR_gun_monitor = TPR_gun_monitor.cpu().numpy()
        # np_FPR_scream_monitor = FPR_scream_monitor.cpu().numpy()
        # np_TPR_scream_monitor = TPR_scream_monitor.cpu().numpy()
        
        # np.save(save_path + "FPR_monitor", np_FPR_monitor)
        # np.save(save_path + "TPR_monitor", np_TPR_monitor)
        # np.save(save_path + "FPR_glass_monitor", np_FPR_glass_monitor)
        # np.save(save_path + "TPR_glass_monitor", np_TPR_glass_monitor)
        # np.save(save_path + "FPR_gun_monitor", np_FPR_gun_monitor)
        # np.save(save_path + "TPR_gun_monitor", np_TPR_gun_monitor)
        # np.save(save_path + "FPR_scream_monitor", np_FPR_scream_monitor)
        # np.save(save_path + "TPR_scream_monitor", np_TPR_scream_monitor)

        # figure
        figure = plt.figure(figsize=(8, 8))
        plt.plot(FPR_monitor, TPR_monitor, marker="o", color="darkblue", label = 'all classes')
        plt.plot(FPR_glass_monitor, TPR_glass_monitor, marker="o", color="red", label = 'glass')
        plt.plot(FPR_gun_monitor, TPR_gun_monitor, marker="o", color="green", label = 'gun')
        plt.plot(FPR_scream_monitor, TPR_scream_monitor, marker="o", color="orange", label = 'scream')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.ylim(0,1)
        plt.xlim(0,1)
        plt.legend(loc = 'lower right')
        plt.grid(axis="both")

        # log figure
        if self.execute_per ==  'step':
            step_name = '%04d' %module.global_step
        elif self.execute_per ==  'epoch':
            step_name = '%04d' %module.current_epoch
        module.logger.experiment.log_figure(figure = figure , artifact_file = f"./{self.stage}/ROC_curve/roc_{step_name}.png", run_id=run_id) 
         

    def reset(self):
        """Reset method of ROC.
        The reset of the class MultiThresholdMetric is called """
        self.FPR_calculator.reset()
        self.TPR_calculator.reset()
        self.FPR_glass_calculator.reset()
        self.TPR_glass_calculator.reset()   
        self.FPR_gun_calculator.reset()
        self.TPR_gun_calculator.reset()
        self.FPR_scream_calculator.reset()
        self.TPR_scream_calculator.reset()

class AUC_ROC(ROC):
    """Implementation for AUC for ROC curve

    Args:
        stage: Whether to `accumulate` and `execute` in (`train`, `valid` and `test`).
        execute_per: Whether to `execute` per (`epoch` or `step`)
        monitored_thresholds: the thresholds that will be used for the multi-precition
        predictor: the class that will be used to predict the preds 
    """
    def __init__(
        self,
        stage: str,
        execute_per: str,
        monitored_thresholds: list,
        predictor: Predict,
        **kwargs,
    ):
        super().__init__(stage=stage, execute_per=execute_per, 
                         monitored_thresholds=monitored_thresholds, 
                         predictor=predictor)
        self.monitored_thresholds = monitored_thresholds
    def execute(self, module: "ThunderModule"):
        """Execute method of AUC.
        We only take the FPR_calculator and TPR_calculator of the super class ROC
        and calculate the AUC using these two vectors.
        The resulted AUC is logged as metric using module.log_dict()

        Args:
            module (ThunderModule):
                ThunderModule whose logger to hijack and add a figure.
        """
        FPR_monitor = self.FPR_calculator.execute(module = module)
        TPR_monitor = self.TPR_calculator.execute(module = module)

        # Calculate the best th according to your requirements
        # In this case, we save the best th for the lowest FPR giving a TPR that at leat 0.9
        th_to_consider_tp = torch.where(TPR_monitor >= 0.9)[0]
        th_idx = torch.argmin(FPR_monitor[th_to_consider_tp])
        best_AUC_th = self.monitored_thresholds[th_idx]

        # Check x values are increasing or decreasing
        dx = FPR_monitor[1:] - FPR_monitor[:-1]
        
        if (dx < 0).any():
            if (dx <= 0).all():
                direction = -1.0
            else:
                raise ValueError(
                    "The `x` tensor is neither increasing or decreasing. Try setting the reorder argument to `True`."
                )
        else:
            direction = 1.0
        # Calculate AUC 
        AUC = torch.trapz(TPR_monitor, FPR_monitor) * direction
        
        # Log AUC
        metric_dict = {}
        metric_dict['auc_roc'] = AUC
        metric_dict['th_auc_roc'] = best_AUC_th
        module.log_dict(metric_dict)