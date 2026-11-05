import torch
import torch.nn as nn
from warnings import warn
from rockpool.typehints import FloatVector
from rockpool.nn.modules import TorchModule
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy, Metric, MetricCollection
from typing import Callable, Dict, Optional, List, Tuple, Union
from foreshore.training_testing.loss import BaseLoss
from foreshore.training_testing.metrics.non_scalar_metrics import BaseNonScalarMetric

def unpack_metrics_dict(metrics_dict: Dict[str, Dict]):
    """Unpack keys with multiple stages, such as "train, test.

    Parameters:
        metrics_dict: Nested dict - {stage1: {metric1: ..., ...}, ..}
    """
    unpacked_dict = dict()
    for stage_key, inner_dict in metrics_dict.items():
        # Remove spaces and split by ",""
        stages = stage_key.replace(" ", "").split(",")
        for s in stages:
            new_metrics = dict()
            for metric_key, metric in inner_dict.items():
                metric.name = metric_key
                new_metrics[metric_key] = metric.clone()
            if s in unpacked_dict:
                unpacked_dict[s].update(new_metrics)
            else:
                unpacked_dict[s] = new_metrics
    return unpacked_dict


class TrainingRockpoolModule(LightningModule):
    """Wrapper for LightningModule that takes care of the metrics.

    Parameters:
        backbone: Torch module that defines the underlying network architecture.
            To load module from file, use `backbone_path` instead.
        backbone_path: str or path-like to a pickled torch module that serves as backbone.
            Can be used as alternative to `backbone`. Ignored if `backbone` is not None
        batch_size: Size of a batch
        losses: Dict of loss class instances as values that will be added together for the total loss.
        metrics (Dict of dict): Keys correspond to experiment stages (such as
            train, test,...), values are dicts holding corresponding metrics.
            Metrics will be logged as 'nested_key/outer_key'
        non_scalar_metrics (List[Dict, BaseNonScalarMetric]): Almost the same API as the other metrics. Each non-scalar
            metric has two callables (`update` executed at the end of each step, `compute` at the end of
            each epoch)
        hp_metric: Identifier of metric in `metrics["test"]` that is to be logged as hp_metric
    """

    def __init__(
        self,
        backbone: nn.Module = TorchModule,
        losses: Dict[str, BaseLoss] = None,
        metrics: Optional[Dict[str, Dict[str, Union[Metric, Accuracy]]]] = None,
        non_scalar_metrics: Optional[Dict[str, BaseNonScalarMetric]] = None,
        hp_metric: Optional[str] = None,
        predictor: Optional[Callable] = None,
        checkpoint_metric: str = "Accuracy",
    ):
        super().__init__()
        self.register_metrics(metrics)
        self.non_scalar_metrics = non_scalar_metrics
        self.save_hyperparameters(ignore=["backbone"])
        self.losses = nn.ModuleDict(losses)
        self._logging_postfix = None

        self.model: TorchModule = backbone.to_torch().to(self.device)
        self.model._record = True
        self.predictor = predictor
        self.checkpoint_metric = checkpoint_metric

    def zero_grad(self, set_to_none: bool = False) -> None:
        """zero_grad flushes the gradients of the model buffers. You require this during training
        because this model is an RNN.

        Args:
            set_to_none (bool, optional): _description_. Defaults to False.
        """
        super().zero_grad(set_to_none)
        for b in self.buffers():
            if b.grad_fn is not None:
                b.detach_()
            else:
                b.requires_grad_(False)

    def param_clamper(self):
        """
        Clamp specific LIF parameters.
        In LIFTorch module time constants (membrane decay parameters) are by default trainable, unless initialized as Constant by the user.
        This clamper guarantees that they do not go out of allowed range during training.
        Please See https://rockpool.ai/reference/_autosummary/nn.modules.LIFTorch.html for more information about this module.
        """
        model = self.model
        for k, v in model.seq.named_children():

            if "LIF" in k:
                leak_mode = v.leak_mode
                if leak_mode == "taus":
                    dt = model.seq.simulation_parameters()[k]["dt"]
                    v.tau_mem.data = v.tau_mem.data.clamp(dt, 100 * dt)
                    v.tau_syn.data = v.tau_syn.data.clamp(dt, 100 * dt)
                elif leak_mode == "decays":
                    v.alpha.data = v.alpha.data.clamp(0.5, 0.99)
                    v.beta.data = v.beta.data.clamp(0.5, 0.99)
                else:
                    raise ValueError(
                        "Time constant training currently is supported for leak_mode=taus or leak_mode=decays"
                    )

        return model

    def forward(self, x: FloatVector) -> FloatVector:
        """Compute the forward method"""
        embedding, _, _ = self.model(x)
        return embedding

    def training_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """Reset model state, pass the training data through the model and get the training loss"""
        # pass data through model
        self.model.reset_state()
        self.zero_grad()
        self.model = self.param_clamper()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="train", data=signal.float(), target=target, output=out, preds=None
        )
        self.execute_non_scalar_metrics(stage="train", execute_per="step")
        # Get loss and log it
        loss, __ = self.get_loss(
            stage="train", preds=None, data=signal.float(), target=target, output=out
        )

        return loss

    def validation_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """Reset model state, pass the validation data through the model and get the validation loss"""
        # pass data through model
        self.model.reset_state()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="valid",
            data=signal.float(),
            target=target,
            output=out,
            preds=prediction,
        )
        self.execute_non_scalar_metrics(stage="valid", execute_per="step")
        # Get loss and log it
        loss, __ = self.get_loss(
            stage="valid", preds=None, data=signal.float(), target=target, output=out
        )

        return loss

    def test_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """Reset model state, pass the test data through the model and get the test loss"""
        self.model.reset_state()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="test",
            data=signal.float(),
            target=target,
            output=out,
            preds=None,
            test_signal_type=self.predictor.signal_type,
            test_threshold=self.predictor.threshold,
        )
        self.execute_non_scalar_metrics(stage="test", execute_per="step")

        # Loss and metrics
        loss, __ = self.get_loss(
            stage="test", preds=None, data=signal.float(), target=target, output=out
        )

        return loss

    def predict(self, outputs: torch.tensor):
        """Predict overrides and disables the base module predict method."""
        raise NotImplementedError(
            "`TrainingRockpoolModule` does not have a predict implementation"
        )

    def register_metrics(self, metrics):
        """Register metrics within module to ensure correct device handling.

        Args:
            metrics (Dict of dict): Keys correspond to experiment stages (such as train, test,...),
            values are dicts holding corresponding metrics.
            Metrics will be logged as 'nested_key/outer_key'
        """
        if metrics is None:
            metrics = dict()
        metrics = unpack_metrics_dict(metrics)

        # Make sure train, valid and test are part of metrics:
        for stage in ("train", "valid", "test"):
            metrics.setdefault(stage, dict())

        # Need to register metrics as modules of self, but can't use ModuleDict here
        # because 'train' is already used as method name
        self.metrics = dict()
        for stage, metric_dict in metrics.items():
            metric_collection = MetricCollection(metric_dict, postfix=f"/{stage}")
            setattr(self, f"{stage}_metrics", metric_collection)
            # Keep handle on all metrics
            self.metrics[stage] = metric_collection

    def log_metrics(self, stage, prog_bar=False, batch_size=None, **kwargs):
        """Log metrics for a given stage in the experiment.

        Args:
            stage (str): Corresponds to a key in `self.metrics` (e.g. 'train', 'valid', 'test')
            prog_bar (bool): Write into progress bar
            batch_size: Size of a batch
            kwargs: Keyword arguments to be passed on to the metrics
        """
        current_metrics = self.metrics[stage]
        metric_dict = current_metrics(model=self, **kwargs)

        self.log_dict(metric_dict, prog_bar=prog_bar, batch_size=batch_size)

        if stage in ["valid", "test"] and self.hparams.hp_metric is not None:
            if (
                hp_key := f"{self.hparams.hp_metric}/{stage}"
            ) in current_metrics.keys():
                self.log("hp_metric", current_metrics[self.hparams.hp_metric])
            else:
                warn(f"hp_metric `{hp_key}` not found in test metrics.")

    def get_loss(self, stage=None, data=None, output=None, preds=None, target=None):
        """Get the loss for a given stage in the experiment.

        Args:
            stage (str): Corresponds to a key in `self.metrics` (e.g. 'train', 'valid', 'test')
            data (torch.Tensor): Input data
            output (torch.Tensor): Output of the model
            preds (torch.Tensor): Predicitons of the model
            target (torch.Tensor): Target output
        """
        log_postfix = ""
        if stage is not None:
            log_postfix += f"/{stage}"
        if self._logging_postfix is not None:
            log_postfix += f"/{self._logging_postfix}"

        calculated = dict()
        total = 0
        for name, loss_instance in self.losses.items():
            key = "loss/" + name + log_postfix
            loss_val = loss_instance(
                data=data, output=output, preds=preds, target=target, model=self
            )
            calculated[key] = loss_val
            total += loss_val
        self.log_dict(calculated, prog_bar=False)
        self.log("loss" + log_postfix, total, prog_bar=True)

        return total, calculated

    def metrics_and_loss(
        self,
        stage=None,
        data=None,
        output=None,
        preds=None,
        target=None,
        prog_bar=False,
        **kwargs,
    ):
        """Call to get the loss and log the metrics

        Args:
            stage (str): Corresponds to a key in `self.metrics` (e.g. 'train', 'valid', 'test')
            data (torch.Tensor): Input data
            output (torch.Tensor): Output of the model
            preds (torch.Tensor): Predicitons of the model
            target (torch.Tensor): Target output
            prog_bar (bool): Write into progress bar
            kwargs: Keyword arguments to be passed on to the metrics
        """
        total_loss, loss_components = self.get_loss(
            stage=stage,
            data=data,
            output=output,
            preds=preds,
            target=target,
        )
        self.log_metrics(
            stage=stage,
            # data=data,
            # output=output,
            preds=preds,
            target=target,
            prog_bar=prog_bar,
            **kwargs,
        )
        return total_loss, loss_components

    def accumulate_non_scalar_metrics(
        self,
        stage: str,
        data: torch.Tensor,
        output: torch.Tensor,
        preds: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ):
        """
        Execute the `accumulate` methods of non scalar metrics.
        We intentionally do not use metrics collection. We want to support metrics that do not share the same signature
        and we do not want to implicitly log them.

        Args:
            stage (str): ('train', 'valid', 'test') stages.
            data: (torch.Tensor): input data
            output: (torch.Tensor): network output
            preds: (torch.Tensor): network predictions
            target: (torch.Tensor): sample targets
            **kwargs: Additional key-word arguments to be passed to the metric
        """

        if self.non_scalar_metrics:
            for _, metric_object in self.non_scalar_metrics.items():
                if stage == metric_object.stage:
                    metric_object.accumulate(
                        module=self,
                        data=data,
                        output=output,
                        preds=preds,
                        target=target,
                        **kwargs,
                    )

    def execute_non_scalar_metrics(self, stage: str, execute_per: str):
        """Execute the `execute` methods of non scalar metrics.

        Args:
            stage (str): ('train', 'valid', 'test', 'hardware_test_spike', 'hardware_test_readout') stages.
            execute_per (str): ('epoch', 'step')
        """
        if self.non_scalar_metrics:
            for _, metric_object in self.non_scalar_metrics.items():
                if (
                    stage == metric_object.stage
                    and execute_per == metric_object.execute_per
                ):
                    metric_object.execute(module=self)
                    metric_object.reset()

    def set_logging_postfix(self, postfix: Optional[str] = None):
        """
        Set the postfix for logging metrics.

        If postfix is None, uses stage name only (e.g., '/train').
        If postfix is provided, appends it to stage name (e.g., '/train/custom').
        """
        if postfix is None:
            for stage, metrics in self.metrics.items():
                # Default postfix is just stage name
                metrics.postfix = f"/{stage}"
        else:
            for stage, metrics in self.metrics.items():
                # If postfix is not None, append to stage
                metrics.postfix = f"/{stage}/{postfix}"
        self._logging_postfix = postfix

    def on_train_epoch_end(self):
        """
        Called when the train epoch ends.

        Executes non-scalar metrics for the train stage, then calls parent implementation.
        """
        self.execute_non_scalar_metrics(stage="train", execute_per="epoch")
        super().on_train_epoch_end()

    def on_test_epoch_end(self):
        """
        Called when the test epoch ends.

        Executes non-scalar metrics for the test stage, then calls parent implementation.
        """
        self.execute_non_scalar_metrics(stage="test", execute_per="epoch")
        super().on_test_epoch_end()

    def on_validation_epoch_end(self):
        """
        Called when the validation epoch ends.

        Executes non-scalar metrics for the valid stage, then calls parent implementation.
        """
        # Non scalar metrics
        self.execute_non_scalar_metrics(stage="valid", execute_per="epoch")
        super().on_validation_epoch_end()

    def on_fit_start(self):
        """
        Called when the fit (training) process starts.

        Delegates to parent implementation.
        """
        super().on_fit_start()

    def on_before_zero_grad(self, optimizer):
        """
        Called before gradients are zeroed.

        Delegates to parent implementation.
        """
        super().on_before_zero_grad(optimizer)


class ThresholdSweep(TrainingRockpoolModule):
    """
    Child class of TrainingRockpoolModule.
    The main addition to this training module is the threshold sweep.
    The training, validation and test steps include an extra computation after passing the data through the model.
    We decide to keep this module separated from the main RockpoolModule as this threshold sweep comes from our decision
    to train the model using membrane potentials (vmem). While we compute our model's loss using the vmem, we evaluate the model
    in spike mode. This decision allows us to have a better control on the mapping of the model in the xylo board.

    log_metrics is also modified to log each metric result using each of the given thresholds and we add register_best_metric
    to be able to visualize a best metric over all regardless of the threhsold use for that specific metric.
    We also log the fluctuation of the best threshold across the training, validation, and test step.
    """

    def __init__(
        self,
        backbone: TorchModule,
        losses: Dict[str, BaseLoss] = None,
        metrics: Optional[Dict[str, Dict[str, Union[Metric, Accuracy]]]] = None,
        non_scalar_metrics: Optional[Dict[str, BaseNonScalarMetric]] = None,
        hp_metric: Optional[str] = None,
        predictor: Optional[Callable] = None,
        monitored_thresholds: List = [0.9, 1.0, 1.1, 1.2],
        checkpoint_metric: str = "BalancedAccuracy",
    ) -> None:
        super().__init__(
            backbone=backbone,
            losses=losses,
            metrics=metrics,
            hp_metric=hp_metric,
            non_scalar_metrics=non_scalar_metrics,
            predictor=predictor,
            checkpoint_metric=checkpoint_metric,
        )

        self.monitored_thresholds = monitored_thresholds

    def register_best_metric(self, metric_dict, stage):
        """
        Check the values of the metrics to be used for saving the checkpoint and choose the best
        metric value together with its corresponding threshold

        Args:
            metric_dict (Dict of dict): Keys correspond to metrics checked for saving a checkpoint,
            values are the value of the corresponding metric.
        """
        best_metric_dic = dict()
        current_metric_value = 0
        for key, value in metric_dict.items():
            if self.checkpoint_metric in key:
                if value >= current_metric_value:
                    current_metric_value = value
                    current_th = key.split("th_")[1].split(f"/{stage}")[0]
                    current_th = float(current_th) / 10

        best_metric_dic[f"{self.checkpoint_metric }"] = current_metric_value
        best_metric_dic["th"] = current_th

        self.log_dict(best_metric_dic)

    def log_metrics(
        self, stage, prog_bar=False, batch_size=None, append_name_metrics=None, **kwargs
    ):
        """
        Overrides the parent log_metrics function.
        Modify the keys of the metrics dictionary to add the threshold used at the moment of the metric calculation

        Args:
            stage (str): Corresponds to a key in `self.metrics` (e.g. 'train', 'valid', 'test')
            prog_bar (bool): Write into progress bar
            batch_size: Size of a batch
            append_name_metrics (str): extra name to add to the metric key
            kwargs: Keyword arguments to be passed on to the metrics
        """
        current_metrics = self.metrics[stage]
        metric_dict = current_metrics(model=self, **kwargs)

        if append_name_metrics:
            new_metric_dict = {}
            for key, value in metric_dict.items():
                key_split = key.split(f"/{stage}")[0]
                new_key = f"{key_split}_{append_name_metrics}/{stage}"
                new_metric_dict[new_key] = value
            self.log_dict(new_metric_dict, prog_bar=prog_bar, batch_size=batch_size)
        else:
            self.log_dict(metric_dict, prog_bar=prog_bar, batch_size=batch_size)

        return new_metric_dict

    def training_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """
        In addition to resetting the model state and passing the data through the model,
        we performed a threhsold sweep. The code expects to receive membrane potentials of
        the output neurons from the model. These membrane potentials are thresholded with
        each of the thresholds specified in `monitored_thresholds`.
        If the membrane potential is greater than the threshold, we register a spike for that paritcular
        neuron on that specific time step. The spiking output is then used to compute the metrics.
        Non scalar metrics and loss for the training step are also computed.
        """
        # pass data through model
        self.model.reset_state()
        self.zero_grad()
        self.model = self.param_clamper()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)
        # Threshold sweep
        for th in self.monitored_thresholds:
            prediction = self.predictor(out, threshold=th).detach().to(self.device)
            th_name = str(th)
            th_name = th_name.replace(".", "")
            _ = self.log_metrics(
                stage="train",
                preds=prediction,
                target=target,
                output=out,
                prog_bar=True,
                append_name_metrics=f"th_{th_name}",
            )

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="train", data=signal.float(), target=target, output=out, preds=None
        )
        self.execute_non_scalar_metrics(stage="train", execute_per="step")
        # Get loss and log it
        loss, __ = self.get_loss(
            stage="train", preds=None, data=signal.float(), target=target, output=out
        )

        return loss

    def validation_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """
        In addition to resetting the model state and passing the data through the model,
        we performed a threhsold sweep. The code expects to receive membrane potentials of
        the output neurons from the model. These membrane potentials are thresholded with
        each of the thresholds specified in `monitored_thresholds`.
        If the membrane potential is greater than the threshold, we register a spike for that paritcular
        neuron on that specific time step. The spiking output is then used to compute the metrics.
        Non scalar metrics and loss for the validation step are also computed.
        """
        # pass data through model
        self.model.reset_state()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)
        all_monitored_metrics = dict()
        for th in self.monitored_thresholds:
            prediction = self.predictor(out, threshold=th).detach().to(self.device)
            th_name = str(th)
            th_name = th_name.replace(".", "")
            new_metrics = self.log_metrics(
                stage="valid",
                preds=prediction,
                target=target,
                output=out,
                prog_bar=True,
                append_name_metrics=f"th_{th_name}",
            )
            for key, value in new_metrics.items():
                all_monitored_metrics[key] = value

        self.register_best_metric(metric_dict=all_monitored_metrics, stage="valid")

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="valid",
            data=signal.float(),
            target=target,
            output=out,
            preds=prediction,
        )
        self.execute_non_scalar_metrics(stage="valid", execute_per="step")
        # Get loss and log it
        loss, __ = self.get_loss(
            stage="valid", preds=None, data=signal.float(), target=target, output=out
        )

        return loss

    def test_step(self, batch: Tuple[FloatVector], batch_idx: int) -> float:
        """
        In addition to resetting the model state and passing the data through the model,
        we performed a threhsold sweep. The code expects to receive membrane potentials of
        the output neurons from the model. These membrane potentials are thresholded with
        each of the thresholds specified in `monitored_thresholds`.
        If the membrane potential is greater than the threshold, we register a spike for that paritcular
        neuron on that specific time step. The spiking output is then used to compute the metrics.
        Non scalar metrics and loss for the test step are also computed.
        """
        # pass data through model
        self.model.reset_state()

        signal, target = batch
        out = self.model(signal.float()).to(self.device)
        for th in self.monitored_thresholds:
            prediction = self.predictor(out, threshold=th).to(self.device)
            th_name = str(th)
            th_name = th_name.replace(".", "")
            _ = self.log_metrics(
                stage="test",
                preds=prediction,
                target=target,
                output=out,
                prog_bar=True,
                append_name_metrics=f"th_{th_name}",
            )

        # Non scalar metrics
        self.accumulate_non_scalar_metrics(
            stage="test",
            data=signal.float(),
            target=target,
            output=out,
            preds=None,
            test_signal_type=self.predictor.signal_type,
            test_threshold=self.predictor.threshold,
        )
        self.execute_non_scalar_metrics(stage="test", execute_per="step")

        # Loss and metrics
        loss, __ = self.get_loss(
            stage="test", preds=None, data=signal.float(), target=target, output=out
        )

        return loss
