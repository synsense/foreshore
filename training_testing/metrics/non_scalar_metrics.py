import torch
import numpy as np
from typing import List, Tuple
from torch import FloatTensor
import matplotlib.pyplot as plt
from predictions.binary import Predict
from abc import ABC, abstractclassmethod
from torchmetrics.metric import Metric
from torchmetrics import ConfusionMatrix as ConfusionMatrix_

class BaseNonScalarMetric(ABC):
    def __init__(
        self,
        stage: str = "train",  # "valid", "test"
        execute_per: str = "epoch",  # "step"
    ):
        """Needs to be implemented by the derived class."""
        self.stage = stage
        self.execute_per = execute_per

    @abstractclassmethod
    def accumulate(
        self,
        module: "TrainingRockpoolModule",
        data: torch.Tensor,
        output: torch.Tensor,
        preds: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ):
        """Needs to be implemented by the derived class.

        Signature should match.
        """
        raise NotImplementedError

    @abstractclassmethod
    def execute(self, module: "TrainingRockpoolModule"):
        """Needs to be implemented by the derived class.

        Signature should match.
        """
        raise NotImplementedError

    @abstractclassmethod
    def reset(self):
        """Needs to be implemented by the derived class.

        This will run after `execute` to reset internal states
        """
        raise NotImplementedError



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

    def execute(self, module: "TrainingRockpoolModule"):
        """Execute method of ROC.
        For each of the initialized metric, we call the execute of the class MultiThresholdMetric.
        Additionally, we create a figure containing the results
        Confussion matrix: displays the TN, FP, TN, and FN elements
        Performance metrics: displays the most relevant metrics for testing (MissRate, BalancedAccuracy and FPR)

        Args:
            module (TrainingRockpoolModule):
                TrainingRockpoolModule whose logger to hijack and add a figure.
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


    def execute(self, module: "TrainingRockpoolModule"):
        """Execute method of MultiThresholdMetric.

        Args:
            module (TrainingRockpoolModule):
                TrainingRockpoolModule whose logger to hijack and add a figure.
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
