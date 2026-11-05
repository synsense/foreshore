import torch
from torch import nn
from typing import List
from numbers import Integral
from abc import ABC, abstractmethod


def _validate_reaction_window(reaction_window, n_time_steps):
    if not isinstance(reaction_window, (list, tuple)) or len(reaction_window) != 2:
        raise ValueError("reaction_window must contain [start, end].")

    start, end = reaction_window

    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in (start, end)
    ):
        raise ValueError("Reaction window boundaries must be integers.")

    if not 0 <= start < end <= n_time_steps:
        raise ValueError(
            "reaction_window must satisfy "
            f"0 <= start < end <= {n_time_steps}; "
            f"received {reaction_window}."
        )


class BaseLoss(nn.Module, ABC):
    """
    Abstract base class for custom loss functions in neural network training.

    This class provides a framework for implementing loss functions that calculate
    a weighted scalar loss during the forward pass. Subclasses must implement the
    `calculate_loss` method to define the unweighted loss computation.

    Parameters:
        weight (float): Scaling factor applied to the final loss value. Default is 1.

    Attributes:
        weight (torch.Tensor): Registered buffer containing the loss weight as a
            non-trainable tensor.
    """

    def __init__(self, weight: float = 1):
        super().__init__()
        self.register_buffer("weight", torch.as_tensor(weight).requires_grad_(False))

    @abstractmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        pass

    def forward(self, data, output, preds, target, model, **kwargs):
        """
        returns the weighted loss by multiplying the unweighted loss by self.weight.
        """
        return self.weight * self.calculate_loss(
            data=data, output=output, preds=preds, target=target, model=model, **kwargs
        )


class BinaryPeakLoss(BaseLoss):
    """
    Loss function for binary classification based on peak membrane potential activity.

    This loss encourages the readout neuron to exhibit high membrane potential (vmem)
    activity around its peak for target samples (target == 1), while suppressing
    activity for non-target samples (target == 0). The peak activity is computed as
    an averaged sum over a sliding window of `max_interval` time steps starting from
    the maximum activation point, with wraparound behavior at sequence boundaries.

    Parameters:
        max_interval (int): Number of consecutive time steps to average around the
            peak for computing target loss.
        weight_nontarget (float): Weighting factor applied to the non-target loss
            component (when target == 0).

    Attributes:
        max_interval (int): Size of the averaging window around the peak.
        weight_nontarget (float): Weight for non-target loss.
        crit (nn.MSELoss): Mean squared error criterion used for both target and
            non-target loss components.
    """

    def __init__(self, max_interval: int, weight_nontarget: float):
        super().__init__()
        if (
            isinstance(max_interval, bool)
            or not isinstance(max_interval, Integral)
            or max_interval <= 0
        ):
            raise ValueError("max_interval must be a positive integer.")
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.crit = nn.MSELoss()

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        vmem = output
        max_interval = self.max_interval
        weight_nontarget = self.weight_nontarget

        loss_target = 0
        loss_nontarget = 0

        nr_time_steps = vmem.size()[1]

        if (target == 1).any():
            vmem_on = vmem[target == 1, :, 0]
            max_indices_start = vmem_on.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            batch_indices_on = torch.arange(vmem_on.size()[0]).long()
            vmem_on_max = vmem_on[batch_indices_on, max_indices] / max_interval
            for i in range(1, max_interval):
                max_indices = torch.clip(max_indices + 1, max=nr_time_steps)
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps] = max_indices_start[
                    max_indices == nr_time_steps
                ]
                vmem_on_max += vmem_on[batch_indices_on, max_indices] / max_interval

            # readout neuron should be active
            loss_target = self.crit(vmem_on_max, torch.ones_like(vmem_on_max) * 1.5)

        if (target != 1).any():
            # readout neuron should be silent
            vmem_off = vmem[target == 0, :, 0]
            loss_nontarget = self.crit(vmem_off, torch.zeros_like(vmem_off))

        # add losses
        loss = loss_target
        loss += weight_nontarget * loss_nontarget

        return loss


class PeakLoss(BaseLoss):
    """
    Loss function for multiclass classification based on peak membrane potential activity.

    This loss extends the binary peak loss concept to multiclass problems. For each
    sample, it encourages the target class readout neuron to show high activity around
    its peak while suppressing activity in all non-target class neurons. Peak activity
    is computed as an averaged sum over `max_interval` consecutive time steps starting
    from the maximum, with wraparound at sequence boundaries.

    Parameters:
        max_interval (int): Number of consecutive time steps to average around the
            peak for computing target loss.
        weight_nontarget (float): Weighting factor applied to the non-target loss
            component (summed across all non-target classes).
        n_classes (int): Total number of classes in the classification problem.
        one_hot (bool): If True, expects target as one-hot encoded tensor and converts
            it to class indices internally. Default is False.

    Attributes:
        max_interval (int): Size of the averaging window around the peak.
        weight_nontarget (float): Weight for non-target loss.
        n_classes (int): Number of output classes.
        crit (nn.MSELoss): Mean squared error criterion used for loss computation.
        one_hot (bool): Whether to convert one-hot targets to indices.
    """

    def __init__(
        self,
        max_interval: int,
        weight_nontarget: float,
        n_classes: int,
        one_hot: bool = False,
    ):
        super().__init__()
        if (
            isinstance(max_interval, bool)
            or not isinstance(max_interval, Integral)
            or max_interval <= 0
        ):
            raise ValueError("max_interval must be a positive integer.")
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.n_classes = n_classes
        self.crit = nn.MSELoss()
        self.one_hot = one_hot

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """
        Loss computation:

        - Target class: MSE between averaged peak activity and 1.5
        - Non-target classes: Sum of MSE between each non-target neuron's vmem and 0
        - Total loss = loss_target + weight_nontarget * loss_nontarget
        """
        vmem = output
        max_interval = self.max_interval
        weight_nontarget = self.weight_nontarget
        n_classes = self.n_classes

        nr_samples = vmem.size()[0]
        nr_time_steps = vmem.size()[1]
        batch_indices = torch.arange(nr_samples).long()

        if self.one_hot:
            target = target.argmax(axis=1)

        vmem_target = vmem[batch_indices, :, target]
        max_indices_start = vmem_target.max(1)[1]
        max_indices = torch.clone(max_indices_start)

        vmem_max_target = vmem_target[batch_indices, max_indices] / max_interval
        for i in range(1, max_interval):
            max_indices = torch.clip(max_indices + 1, max=nr_time_steps)
            # when we reach the end of the array we jump back to the first max_index
            max_indices[max_indices == nr_time_steps] = max_indices_start[
                max_indices == nr_time_steps
            ]
            vmem_max_target += vmem_target[batch_indices, max_indices] / max_interval

        # target readout neuron should be active
        loss_target = self.crit(vmem_max_target, torch.ones_like(vmem_max_target) * 1.5)

        loss_nontarget = 0
        # other readout neuron should be silent
        for i in range(1, n_classes):
            vmem_nontarget = vmem[batch_indices, :, (target + i) % n_classes]

            loss_nontarget += self.crit(
                vmem_nontarget, torch.zeros_like(vmem_nontarget)
            )

        # add losses
        loss = loss_target
        loss += weight_nontarget * loss_nontarget

        return loss


class VmemLoss(BaseLoss):
    """
    Loss function based on membrane potential within specified time windows.

    This loss encourages target class neurons to maintain high membrane potential
    within a defined reaction window and optionally after it, while keeping all
    non-target neurons silent throughout the entire sequence.

    Parameters:
        reaction_window (List[int]): Two-element list [start, end] specifying the
            time window indices where target neurons should be active.
        weight_target_post_reaction (float): Weighting factor for the post-reaction
            window loss component (activity after reaction_window[1]).
        weight_nontarget (float): Weighting factor for the non-target loss component.
        n_classes (int): Total number of classes in the classification problem.

    Attributes:
        reaction_window (List[int]): Time window for target activation.
        weight_target_post_reaction (float): Weight for post-reaction loss.
        weight_nontarget (float): Weight for non-target loss.
        n_classes (int): Number of output classes.
        crit (nn.MSELoss): Mean squared error criterion used for loss computation.

    """

    def __init__(
        self,
        reaction_window: List,
        weight_target_post_reaction: float,
        weight_nontarget: float,
        n_classes: int,
    ):
        super().__init__()
        self.weight_nontarget = weight_nontarget
        self.n_classes = n_classes
        self.reaction_window = reaction_window
        self.weight_target_post_reaction = weight_target_post_reaction
        self.crit = nn.MSELoss()

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """
        Loss computation:
            - Reaction window: MSE between target neuron vmem and 1.5
            - Post-reaction window (if sequence extends beyond reaction_window[1]):
                MSE between target neuron vmem and 1.5, weighted by weight_target_post_reaction
            - Non-target neurons: Sum of MSE between each non-target neuron's vmem and 0
            - Total loss = loss_reaction_window + weight_target_post_reaction * loss_post_reaction
                + weight_nontarget * loss_nontarget
        """
        _validate_reaction_window(self.reaction_window, output.size(1))
        vmem = output

        nr_time_steps = vmem.size()[1]

        # membrane potential of target neurons in reaction window
        vmem_target_reaction_window = vmem[
            torch.arange(vmem.size()[0]).long(),
            self.reaction_window[0] : self.reaction_window[1],
            target,
        ]

        # target readout neuron should be active in reaction window
        loss_reaction_window = self.crit(
            vmem_target_reaction_window,
            torch.ones_like(vmem_target_reaction_window) * 1.5,
        )

        if nr_time_steps > self.reaction_window[1]:
            vmem_target_post_reaction = vmem[
                torch.arange(vmem.size()[0]).long(), self.reaction_window[1] :, target
            ]

            loss_post_reaction = self.crit(
                vmem_target_post_reaction,
                torch.ones_like(vmem_target_post_reaction) * 1.5,
            )

        # other readout neurons should be silent at all time steps
        loss_nontarget = 0
        for i in range(1, self.n_classes):
            vmem_nontarget = vmem[
                torch.arange(vmem.size()[0]).long(), :, (target + i) % self.n_classes
            ]
            loss_nontarget += self.crit(
                vmem_nontarget, torch.zeros_like(vmem_nontarget)
            )

        # add losses
        loss = loss_reaction_window
        if nr_time_steps > self.reaction_window[1]:
            loss += self.weight_target_post_reaction * loss_post_reaction
        loss += self.weight_nontarget * loss_nontarget

        return loss


class SpikeLoss(BaseLoss):
    """
    Loss function based on average spike probability within specified time windows.

    This loss encourages target class neurons to emit spikes at a target probability
    within a defined reaction window and optionally after it, while non-target neurons
    should emit spikes at a specified (typically low) probability throughout the
    entire sequence.

    Parameters:
        reaction_window (List[int]): Two-element list [start, end] specifying the
            time window indices where target neurons should spike.
        spike_probability_target (float): Target average spike probability for target
            neurons (both in reaction window and post-reaction).
        spike_probability_nontarget (float): Target average spike probability for
            non-target neurons.
        weight_target_post_reaction (float): Weighting factor for the post-reaction
            window loss component.
        weight_nontarget (float): Weighting factor for the non-target loss component.
        n_classes (int): Total number of classes in the classification problem.

    Attributes:
        reaction_window (List[int]): Time window for target spiking.
        spike_probability_target (float): Target spike probability for target neurons.
        spike_probability_nontarget (float): Target spike probability for non-target neurons.
        weight_target_post_reaction (float): Weight for post-reaction loss.
        weight_nontarget (float): Weight for non-target loss.
        n_classes (int): Number of output classes.
        crit (nn.MSELoss): Mean squared error criterion used for loss computation.


    """

    def __init__(
        self,
        reaction_window: List,
        spike_probability_target: float,
        spike_probability_nontarget: float,
        weight_target_post_reaction: float,
        weight_nontarget: float,
        n_classes: int,
    ):
        super().__init__()
        self.weight_nontarget = weight_nontarget
        self.n_classes = n_classes
        self.reaction_window = reaction_window
        self.spike_probability_target = spike_probability_target
        self.spike_probability_nontarget = spike_probability_nontarget
        self.weight_target_post_reaction = weight_target_post_reaction
        self.crit = nn.MSELoss()

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """
        Loss computation:
            - Reaction window: MSE between mean target spike activity and spike_probability_target
            - Post-reaction window (if sequence extends beyond reaction_window[1]):
                MSE between mean target spike activity and spike_probability_target,
                weighted by weight_target_post_reaction
            - Non-target neurons: Sum of MSE between mean spike activity and spike_probability_nontarget
            - Total loss = loss_reaction_window + weight_target_post_reaction * loss_post_reaction
                + weight_nontarget * loss_nontarget
        """
        _validate_reaction_window(self.reaction_window, output.size(1))
        spikes = output

        nr_time_steps = spikes.size()[1]

        # activity of target neurons in reaction window
        spikes_target_reaction_window = torch.mean(
            spikes[
                torch.arange(spikes.size()[0]).long(),
                self.reaction_window[0] : self.reaction_window[1],
                target,
            ],
            axis=1,
        )

        # target readout neuron should emit spikes_target on average
        loss_reaction_window = self.crit(
            spikes_target_reaction_window,
            torch.ones_like(spikes_target_reaction_window)
            * self.spike_probability_target,
        )

        if nr_time_steps > self.reaction_window[1]:
            spikes_target_post_reaction = torch.mean(
                spikes[
                    torch.arange(spikes.size()[0]).long(),
                    self.reaction_window[1] :,
                    target,
                ],
                axis=1,
            )

            loss_post_reaction = self.crit(
                spikes_target_post_reaction,
                torch.ones_like(spikes_target_post_reaction)
                * self.spike_probability_target,
            )

        # target readout neuron should emit spike_probability_nontarget on average
        loss_nontarget = 0
        for i in range(1, self.n_classes):
            spikes_nontarget = torch.mean(
                spikes[
                    torch.arange(spikes.size()[0]).long(),
                    :,
                    (target + i) % self.n_classes,
                ],
                axis=1,
            )
            loss_nontarget += self.crit(
                spikes_nontarget,
                torch.ones_like(spikes_nontarget) * self.spike_probability_nontarget,
            )

        # add losses
        loss = loss_reaction_window
        if nr_time_steps > self.reaction_window[1]:
            loss += self.weight_target_post_reaction * loss_post_reaction
        loss += self.weight_nontarget * loss_nontarget

        return loss


class MultilabelBinaryPeakLoss(BaseLoss):
    """
    Binary peak loss for multilabel classification with embedded noise periods.

    This loss is designed for binary classification tasks where the input signal
    contains an audio segment of interest embedded within noise. It separately
    penalizes activity during the audio period (based on the multilabel target)
    and during the noise periods (always suppressed).

    Parameters:
        dt (float): Time step duration of the model in seconds.
        max_interval (int): Number of consecutive time steps to average around the
            peak for computing target loss during the audio period.
        weight_nontarget (float): Weighting factor for the non-target loss during
            the audio period (when audio is not present).
        weight_nontarget_noise (float): Weighting factor for the loss during noise
            periods (before and after the audio segment).
        audio_length (int): Duration of the audio segment in seconds.
        noise_length (int): Duration of the embedded noise in seconds.
        two_sided (bool): If True, noise is present both before and after the audio;
            if False, noise is only before the audio.

    Attributes:
        dt (float): Model time step.
        max_interval (int): Averaging window size around peak.
        weight_nontarget (float): Weight for non-target audio period loss.
        weight_nontarget_noise (float): Weight for noise period loss.
        audio_length (int): Audio duration in seconds.
        noise_length (int): Noise duration in seconds.
        two_sided (bool): Whether noise surrounds audio on both sides.
        crit (nn.MSELoss): Mean squared error criterion.
    """

    def __init__(
        self,
        dt: float,
        max_interval: int,
        weight_nontarget: float,
        weight_nontarget_noise: float,
        audio_length: int,
        noise_length: int,
        two_sided: bool,
    ):

        super().__init__()
        if (
            isinstance(max_interval, bool)
            or not isinstance(max_interval, Integral)
            or max_interval <= 0
        ):
            raise ValueError("max_interval must be a positive integer.")
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.weight_nontarget_noise = weight_nontarget_noise
        self.crit = nn.MSELoss()
        self.dt = dt
        self.audio_length = audio_length
        self.noise_length = noise_length
        self.two_sided = two_sided

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """
        Loss computation:
            - Audio period with target present: MSE between averaged peak vmem and 1.5
            - Audio period without target: MSE between vmem and 0
            - Noise periods (lead and trail): MSE between vmem and 0
            - Total loss = loss_target + weight_nontarget * loss_nontarget
                + weight_nontarget_noise * (loss_noise_lead + loss_noise_trail)
        """
        signal_length_sec = self.audio_length
        audio_target_location = torch.arange(0, self.audio_length, 1)
        if self.two_sided:
            audio_target_location += self.noise_length
            signal_length_sec += self.noise_length * 2
        else:
            audio_target_location += self.noise_length
            signal_length_sec += self.noise_length

        # assert output.size()[1] == signal_length_sec * self.dt
        vmem = output
        max_interval = self.max_interval
        loss_target = 0
        loss_nontarget = 0
        loss_nontarget_noise = 0

        nr_steps_noise_lead = [0, int(self.noise_length / self.dt)]
        nr_steps_audio = [
            nr_steps_noise_lead[1],
            nr_steps_noise_lead[1] + int(self.audio_length / self.dt),
        ]
        if self.two_sided:
            nr_steps_noise_trail = [
                nr_steps_audio[1],
                nr_steps_audio[1] + int(self.noise_length / self.dt),
            ]

        # audio_target_location = torch.tensor([1,2,3])

        # Get the indices where the audio is the class we want to identify
        class_audio = (torch.sum(target[:, audio_target_location], axis=1) > 0).cpu()
        class_audio = torch.where(class_audio == True)[0]
        class_no_audio = (
            torch.sum(target[:, audio_target_location], axis=1) == 0
        ).cpu()
        class_no_audio = torch.where(class_no_audio == True)[0]

        nr_time_steps_reaction_window = nr_steps_audio[1] - nr_steps_audio[0]
        # Calculate the loss of the vmem during the audio period
        if (
            class_audio.numel() > 0
        ):  # We check if any of the samples in the batch has label 1 in the audio period
            vmem_on = vmem[class_audio, nr_steps_audio[0] : nr_steps_audio[1], 0]
            max_indices_start = vmem_on.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            batch_indices_on = torch.arange(vmem_on.size()[0]).long()
            vmem_on_max = vmem_on[batch_indices_on, max_indices] / max_interval

            for i in range(1, max_interval):
                max_indices = torch.clip(
                    max_indices + 1, max=nr_time_steps_reaction_window
                )
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps_reaction_window] = (
                    max_indices_start[max_indices == nr_time_steps_reaction_window]
                )
                vmem_on_max += vmem_on[batch_indices_on, max_indices] / max_interval

            # readout neuron should be active
            loss_target = self.crit(vmem_on_max, torch.ones_like(vmem_on_max) * 1.5)

        # Calculate the loss of the vmem during the audio period
        if (
            class_no_audio.numel() > 0
        ):  # We check if any of the samples in the batch has label 0 in the audio period
            # readout neuron should be silent
            vmem_off = vmem[class_no_audio, nr_steps_audio[0] : nr_steps_audio[1], 0]
            loss_nontarget = self.crit(vmem_off, torch.zeros_like(vmem_off))

        # Calculate the loss of the vmem during the noise period before and after the audio period
        vmem_noise_lead = vmem[:, nr_steps_noise_lead[0] : nr_steps_noise_lead[1], 0]
        loss_nontarget_noise = self.crit(
            vmem_noise_lead, torch.zeros_like(vmem_noise_lead)
        )
        if self.two_sided:
            vmem_noise_trail = vmem[
                :, nr_steps_noise_trail[0] : nr_steps_noise_trail[1], 0
            ]
            loss_nontarget_noise = loss_nontarget_noise + self.crit(
                vmem_noise_trail, torch.zeros_like(vmem_noise_trail)
            )

        # add losses
        loss = loss_target
        loss += self.weight_nontarget * loss_nontarget
        loss += self.weight_nontarget_noise * loss_nontarget_noise

        return loss


class BinaryLatencyControlPeakLoss(BaseLoss):
    """
    Binary peak loss with explicit control over the reaction time window.

    This loss function is designed for binary classification where the timing of
    neural response matters. It encourages target neurons to be silent before a
    specified reaction window, active within the window, and optionally active
    (but at reduced level) after the window. Non-target neurons should remain
    silent throughout.

    Parameters:
        max_interval (int): Number of consecutive time steps to average around the
            peak within the reaction window.
        weight_nontarget (float): Weighting factor for the non-target loss component.
        reaction_window (List[int]): Two-element list [start, end] specifying the
            time window where target neurons should exhibit peak activity.

    Attributes:
        max_interval (int): Averaging window size around peak within reaction window.
        weight_nontarget (float): Weight for non-target loss.
        reaction_window (List[int]): Time window for target activation.
        crit (nn.MSELoss): Mean squared error criterion.
    """

    def __init__(
        self, max_interval: int, weight_nontarget: float, reaction_window: list
    ):
        super().__init__()
        if (
            isinstance(max_interval, bool)
            or not isinstance(max_interval, Integral)
            or max_interval <= 0
        ):
            raise ValueError("max_interval must be a positive integer.")
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.crit = nn.MSELoss()
        self.reaction_window = (
            reaction_window  # The range where we want to force the neuron to spike
        )

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """
        Loss computation:
            - Pre-reaction window (target samples): MSE between vmem and 0
            - Reaction window (target samples): MSE between averaged peak vmem and 1.5
            - Post-reaction window (target samples, if present): MSE between vmem and 0.5
            - Non-target samples: MSE between vmem and 0 across all time steps
            - Total loss = loss_target + loss_out_reaction_window + weight_nontarget * loss_nontarget
        """
        _validate_reaction_window(self.reaction_window, output.size(1))
        vmem = output
        max_interval = self.max_interval
        weight_nontarget = self.weight_nontarget

        loss_target = 0
        loss_nontarget = 0
        loss_out_reaction_window = 0

        nr_time_steps = vmem.size()[1]
        nr_time_steps_reaction_window = (
            self.reaction_window[1] - self.reaction_window[0]
        )

        if (target == 1).any():
            vmem_pre_reaction_window = vmem[target == 1, : self.reaction_window[0], 0]
            vmem_reaction_window = vmem[
                target == 1, self.reaction_window[0] : self.reaction_window[1], 0
            ]

            if nr_time_steps > self.reaction_window[1]:
                vmem_post_reaction_window = vmem[
                    target == 1, self.reaction_window[1] :, 0
                ]

            max_indices_start = vmem_reaction_window.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            batch_indices_on = torch.arange(vmem_reaction_window.size()[0]).long()
            vmem_on_max = (
                vmem_reaction_window[batch_indices_on, max_indices] / max_interval
            )
            for i in range(1, max_interval):
                max_indices = torch.clip(
                    max_indices + 1, max=nr_time_steps_reaction_window
                )
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps_reaction_window] = (
                    max_indices_start[max_indices == nr_time_steps_reaction_window]
                )
                vmem_on_max += (
                    vmem_reaction_window[batch_indices_on, max_indices] / max_interval
                )

            # readout neuron should be active in reaction window
            loss_target = self.crit(vmem_on_max, torch.ones_like(vmem_on_max) * 1.5)
            loss_out_reaction_window = vmem.new_zeros(())
            if self.reaction_window[0] > 0:
                loss_out_reaction_window = self.crit(
                    vmem_pre_reaction_window, torch.zeros_like(vmem_pre_reaction_window)
                )

            if nr_time_steps > self.reaction_window[1]:
                loss_out_reaction_window += self.crit(
                    vmem_post_reaction_window,
                    torch.ones_like(vmem_post_reaction_window) * 0.5,
                )

        if (target != 1).any():
            # readout neuron should be silent
            vmem_off = vmem[target == 0, :, 0]
            loss_nontarget = self.crit(vmem_off, torch.zeros_like(vmem_off))

        # add losses
        loss = loss_target + loss_out_reaction_window
        loss += weight_nontarget * loss_nontarget

        return loss
