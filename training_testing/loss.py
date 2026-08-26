from typing import List

import torch
from torch import nn
from abc import ABC, abstractmethod

class BaseLoss(nn.Module, ABC):
    """Calculates loss in forward call.

    Parameters:
        weight (float): Weight to scale the loss
    """

    def __init__(self, weight: float = 1):
        super().__init__()
        self.register_buffer("weight", torch.as_tensor(weight).requires_grad_(False))

    @abstractmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        """Calculate unweighted loss.

        Parameters:
            data: Input to the model
            output: Model output
            preds: Predictions
            target: The target
            model: Reference to the LightningModule
        Returns:
            torch.tensor: Unweighted scalar loss
        """
        pass

    def forward(self, data, output, preds, target, model, **kwargs):
        """Calculate weighted loss.

        Parameters:
            data: Input to the model
            output: Model output
            preds: Predictions
            target: The target
            model: Reference to the LightningModule
        Returns:
            torch.tensor: Scalar loss, weighted by self.weight
        """
        return self.weight * self.calculate_loss(
            data=data, output=output, preds=preds, target=target, model=model, **kwargs
        )


class BinaryPeakLoss(BaseLoss):
    def __init__(self, max_interval: int, weight_nontarget: float):
        super().__init__()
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
    def __init__(self,max_interval: int, weight_nontarget: float, n_classes: int, one_hot: bool=False):
        super().__init__()
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.n_classes = n_classes
        self.crit = nn.MSELoss()
        self.one_hot = one_hot

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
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
            max_indices = torch.clone(max_indices_start)
            vmem_max_nontarget = (
                vmem_nontarget[batch_indices, max_indices] / max_interval
            )
            for i in range(1, max_interval):
                max_indices = torch.clip(max_indices + 1, max=nr_time_steps)
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps] = max_indices_start[
                    max_indices == nr_time_steps
                ]
                vmem_max_nontarget += (
                    vmem_nontarget[batch_indices, max_indices] / max_interval
                )
            loss_nontarget += self.crit(
                vmem_nontarget, torch.zeros_like(vmem_nontarget)
            )

        # add losses
        loss = loss_target
        loss += weight_nontarget * loss_nontarget

        return loss

class PeakLoss_supress_background(BaseLoss):
    def __init__(self,max_interval: int, weight_nontarget: float, n_classes: int, one_hot: bool=False):
        super().__init__()
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.n_classes = n_classes
        self.crit = nn.MSELoss()
        self.one_hot = one_hot

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        vmem = output
        max_interval = self.max_interval
        weight_nontarget = self.weight_nontarget
        n_classes = self.n_classes

        nr_samples = vmem.size()[0]
        nr_time_steps = vmem.size()[1]
        batch_indices = torch.arange(nr_samples).long()

        if self.one_hot:
            target = target.argmax(axis=1)

        if (target != 3).any():
            samples_no_background = torch.where(target!=3)[0]
            target_no_background = target[torch.where(target!=3)[0]]
            n_samples_no_background = torch.arange(samples_no_background.shape[0]).long()
            
            vmem_all_no_backgorund = vmem[samples_no_background, :, :]
            vmem_target = vmem_all_no_backgorund[n_samples_no_background, :, target_no_background]
            max_indices_start = vmem_target.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            vmem_max_target = vmem_target[n_samples_no_background, max_indices] / max_interval
            for i in range(1, max_interval):
                max_indices = torch.clip(max_indices + 1, max=nr_time_steps)
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps] = max_indices_start[
                    max_indices == nr_time_steps
                ]
                vmem_max_target += vmem_target[n_samples_no_background, max_indices] / max_interval

            # target readout neuron should be active
            loss_target = self.crit(vmem_max_target, torch.ones_like(vmem_max_target) * 1.5)

            loss_nontarget = 0
            max_indices_start = vmem[batch_indices, :, target].max(1)[1]
            # other readout neuron should be silent
            for i in range(1, n_classes):
                vmem_nontarget = vmem[batch_indices, :, (target + i) % n_classes]
                max_indices = torch.clone(max_indices_start)
                vmem_max_nontarget = (
                    vmem_nontarget[batch_indices, max_indices] / max_interval
                )
                for i in range(1, max_interval):
                    max_indices = torch.clip(max_indices + 1, max=nr_time_steps)
                    # when we reach the end of the array we jump back to the first max_index
                    max_indices[max_indices == nr_time_steps] = max_indices_start[
                        max_indices == nr_time_steps
                    ]
                    vmem_max_nontarget += (
                        vmem_nontarget[batch_indices, max_indices] / max_interval
                    )
                loss_nontarget += self.crit(
                    vmem_nontarget, torch.zeros_like(vmem_nontarget)
                )
        if (target == 3).any():
            samples_background = torch.where(target==3)[0]
            # all readout neurons should be silent
            vmem_off = vmem[samples_background, :, :]
            loss_nontarget += self.crit(vmem_off, torch.zeros_like(vmem_off))

        # add losses
        loss = loss_target
        loss += weight_nontarget * loss_nontarget

        return loss

class VmemLoss(BaseLoss):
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
    Calculate the peak loss for a binary classification problem, when using 
    multilabel data for training.

    Parameters:
        max_interval (int): size of the interval to calculate the loss 
        weight_nontarget (float): weight to multiply the loss when comparing the vmem with the non target criteria (zero)
        weight_nontarget_noise (float): weight to multiply the loss when comparing the vmem 
                                        during the time window where the embedded noise is present

        crit: criterion to be use for the loss (MSE)
        dt (float): dt of the model
        audio_length (int) : duration of the audio class duration in seconds
        noise_length (int) : duration of the noise added to the sound class in seconds
        two_sided (bool): weather the noise was added to the sample at the beginning and at the end
    """
    def __init__(self, dt: float, max_interval: int, 
                 weight_nontarget: float, weight_nontarget_noise: float,
                 audio_length: int, noise_length: int, two_sided: bool):

        super().__init__()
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
        signal_length_sec = self.audio_length
        audio_target_location = torch.arange(0,self.audio_length,1)
        noise_location = torch.tensor([0,4])
        if self.two_sided:
            audio_target_location += self.noise_length
            signal_length_sec += self.noise_length * 2
        else:
            audio_target_location += self.noise_length
            signal_length_sec += self.noise_length

        #assert output.size()[1] == signal_length_sec * self.dt
        vmem = output
        max_interval = self.max_interval
        loss_target = 0
        loss_nontarget = 0
        loss_nontarget_noise = 0

        nr_steps_noise_lead = [0, int(self.noise_length/self.dt)]
        nr_steps_audio = [nr_steps_noise_lead[1], nr_steps_noise_lead[1] + int(self.audio_length/self.dt)]
        if self.two_sided: 
            nr_steps_noise_trail = [nr_steps_audio[1], nr_steps_audio[1] + int(self.noise_length/self.dt)]
        else:
            nr_steps_noise_trail[nr_steps_audio[1], nr_steps_audio[1]]

        #audio_target_location = torch.tensor([1,2,3])

        # Get the indices where the audio is the class we want to identify, i.e cry samples
        class_audio = (torch.sum(target[:,audio_target_location], axis =1) > 0).cpu()
        class_audio = torch.where(class_audio == True)[0]
        class_no_audio = (torch.sum(target[:,audio_target_location], axis =1) == 0).cpu()
        class_no_audio = torch.where(class_no_audio == True)[0]

        nr_time_steps_reaction_window = nr_steps_audio[1] - nr_steps_audio[0]
        # Calculate the loss of the vmem during the audio period, when the audio was a cry
        if class_audio.any(): # We check if any of the samples in the batch has label 1 in the audio period
            vmem_on = vmem[class_audio, nr_steps_audio[0]:nr_steps_audio[1], 0]
            max_indices_start = vmem_on.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            batch_indices_on = torch.arange(vmem_on.size()[0]).long()
            vmem_on_max = vmem_on[batch_indices_on, max_indices] / max_interval
            
            for i in range(1, max_interval):
                max_indices = torch.clip(max_indices + 1, max=nr_time_steps_reaction_window)
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps_reaction_window] = max_indices_start[
                    max_indices == nr_time_steps_reaction_window
                ]
                vmem_on_max += vmem_on[batch_indices_on, max_indices] / max_interval
            
            # readout neuron should be active
            loss_target = self.crit(vmem_on_max, torch.ones_like(vmem_on_max) * 1.5)

        # Calculate the loss of the vmem during the audio period, when the audio was a not cry
        if (class_no_audio).any(): # We check if any of the samples in the batch has label 0 in the audio period
            # readout neuron should be silent
            vmem_off = vmem[class_no_audio, nr_steps_audio[0]:nr_steps_audio[1], 0]
            loss_nontarget = self.crit(vmem_off, torch.zeros_like(vmem_off))

        # Calculate the loss of the vmem during the noise period before and after the audio period
        vmem_noise_lead = vmem[:, nr_steps_noise_lead[0]:nr_steps_noise_lead[1], 0]
        loss_nontarget_noise_lead = self.crit(vmem_noise_lead, torch.zeros_like(vmem_noise_lead))
        vmem_noise_trail = vmem[:, nr_steps_noise_trail[0]:nr_steps_noise_trail[1], 0]
        loss_nontarget_noise_trail = self.crit(vmem_noise_trail, torch.zeros_like(vmem_noise_trail))

        loss_nontarget_noise = loss_nontarget_noise_lead + loss_nontarget_noise_trail

        # add losses
        loss = loss_target
        loss += self.weight_nontarget * loss_nontarget
        loss += self.weight_nontarget_noise * loss_nontarget_noise

        return loss
    
class BinaryLatencyControlPeakLoss(BaseLoss):
    """
    Calculate the loss for a binary classification problem controlling the time window where
    the peak loss should be calculated.

    Parameters:
        max_interval (int): size of the interval to calculate the loss 
        weight_nontarget (float): weight to multiply the loss when comparing the vmem with the non target criteria (zero)
        weight_pre_reaction_window (float): weight to multiply the loss when comparing the vmem outside the reaction window
        crit: criterion to be use for the loss (MSE)
        reaction_window (tupple) : the time window (start and en times) when the peak loss should be calculated
    """

    def __init__(self, max_interval: int, weight_nontarget: float, weight_pre_reaction_window: float, reaction_window: list):
        super().__init__()
        self.max_interval = max_interval
        self.weight_nontarget = weight_nontarget
        self.crit = nn.MSELoss()
        self.reaction_window = reaction_window #The range where we want to force the neuron to spike
        self.weight_pre_reaction_window = weight_pre_reaction_window

    # @staticmethod
    def calculate_loss(self, data, output, preds, target, model, **kwargs):
        vmem = output
        max_interval = self.max_interval
        weight_nontarget = self.weight_nontarget
        weight_pre_reaction_window = self.weight_pre_reaction_window
        

        loss_target = 0
        loss_nontarget = 0
        loss_out_reaction_window = 0

        nr_time_steps = vmem.size()[1]
        nr_time_steps_reaction_window = self.reaction_window[1] - self.reaction_window[0]

        if (target == 1).any():
            vmem_pre_reaction_window = vmem[target == 1, :self.reaction_window[0], 0]
            vmem_reaction_window = vmem[target == 1, self.reaction_window[0] : self.reaction_window[1], 0]

            if nr_time_steps > self.reaction_window[1]:    
                vmem_post_reaction_window = vmem[target == 1, self.reaction_window[1]:, 0]
            
            max_indices_start = vmem_reaction_window.max(1)[1]
            max_indices = torch.clone(max_indices_start)

            batch_indices_on = torch.arange(vmem_reaction_window.size()[0]).long()
            vmem_on_max = vmem_reaction_window[batch_indices_on, max_indices] / max_interval 
            for i in range(1, max_interval):
                max_indices = torch.clip(max_indices + 1, max=nr_time_steps_reaction_window)
                # when we reach the end of the array we jump back to the first max_index
                max_indices[max_indices == nr_time_steps_reaction_window] = max_indices_start[
                    max_indices == nr_time_steps_reaction_window
                ]
                vmem_on_max += vmem_reaction_window[batch_indices_on, max_indices] / max_interval

            # readout neuron should be active in reaction window
            loss_target = self.crit(vmem_on_max, torch.ones_like(vmem_on_max) * 1.5)
            loss_out_reaction_window = self.crit(vmem_pre_reaction_window, torch.zeros_like(vmem_pre_reaction_window) * weight_pre_reaction_window)
            if nr_time_steps > self.reaction_window[1]: 
                loss_out_reaction_window += self.crit(vmem_post_reaction_window, torch.ones_like(vmem_post_reaction_window) * 0.5)


        if (target != 1).any():
            # readout neuron should be silent
            vmem_off = vmem[target == 0, :, 0]
            loss_nontarget = self.crit(vmem_off, torch.zeros_like(vmem_off))

        # add losses
        loss = loss_target + loss_out_reaction_window
        loss += weight_nontarget * loss_nontarget

        return loss



