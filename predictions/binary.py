from typing import Optional

import torch
from torch import FloatTensor
from torchmetrics.utilities.compute import _safe_divide
import torch.nn.functional as F

__all__ = [
    "BinarySamplePrediction",
    "Predict",
    "BinarySamplePrediction_PerSecond",
    "BinarySamplePrediction_with_delay",
    "NonBinarySamplePrediction"
]


class Predict:
    def __call__(self, signal: FloatTensor) -> FloatTensor:
        pass


class BinarySamplePrediction(Predict):
    """Computes the binary classification decision of the network over the entire sample. I.e. the
    output is a single decision without time dimension.

    Args:
        signal_type (str): 'spikes' or 'vmem', prediction is done based on one of these output signal types
        threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

    Returns:

        1 : if neuron fires at least once
        0 : if the neuron is silent.
    """

    def __init__(self, signal_type: str, threshold: Optional[float] = None):
        self.signal_type = signal_type
        self.threshold = threshold

    def __call__(
        self, signal: FloatTensor, threshold: Optional[float] = None
    ) -> FloatTensor:
        """Computes the prediction.

        Args:
            signal (FloatTensor): continuous time series (usually Vmem). dim : (batch_size, n_time_steps, 1)
        Kwargs:
            threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

        Returns:
            FloatTensor: Binary prediction results [0., 1., 0., ...] dim : (batch_size, )
        """
        assert signal.size()[2] == 1

        if threshold is not None:
            # If a threshold was defined in the initialization, it will overwrite it
            self.threshold = threshold

        if self.signal_type == "vmem":
            assert (
                self.threshold is not None
            ), "Can't return a prediciton for a signal_type vmem if no threhsold has been specified"
            spikes = (signal >= self.threshold) * 1.0
        elif self.signal_type == "spikes":
            if self.threshold is not None:
                print(
                    "The prediciton will be calculated directly on the spikes, the given threshold will be ignored"
                )
            spikes = signal
        else:
            raise ValueError("Signal type  must be either 'vmem' or 'spikes'")

        spike_sum = torch.sum(spikes, dim=1)  # batch_size x n_classes

        spiked_or_not = torch.clamp(spike_sum, 0, 1)
        return torch.squeeze(spiked_or_not)  # batch_size


class BinaryMultiThresholdPrediction(Predict):
    """Computes the binary classification decision of the network over the entire sample. I.e. the
    output is a single decision without time dimension, by applying multiple thresholds.
    This class can only be used when the signal is a membrane potential.

    1 : if neuron fires at least once
    0 : if the neuron is silent.
    """

    def __init__(self, monitored_thresholds):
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
        assert signal.size()[2] == 1

        batch_size = signal.size()[0]
        multithreshold_prediction = torch.zeros(
            (batch_size, len(self.monitored_thresholds))
        )
        for th, threshold in enumerate(self.monitored_thresholds):
            spikes = (signal >= threshold) * 1.0
            spike_sum = torch.sum(spikes, dim=1)  # batch_size x n_classes
            spiked_or_not = torch.clamp(spike_sum, 0, 1)
            multithreshold_prediction[:, th] = torch.squeeze(spiked_or_not)

        return multithreshold_prediction  # batch_size x monitored_threhsolds


class BinarySamplePrediction_PerSecond(Predict):
    """Computes the binary classification decision of the network over the entire sample and with one prediction in second. I.e. the
    output is a list of decisions (one decision per second).

    1 : if neuron fires at least once
    0 : if the neuron is silent.
    """

    def __init__(self, signal_type, dt, threshold: Optional[float] = None):
        self.signal_type = signal_type
        self.threshold = threshold
        self.dt = dt

    def __call__(
        self, signal: FloatTensor, threshold: Optional[float] = None
    ) -> FloatTensor:
        """Computes the prediction.

        Args:
            signal (FloatTensor): continuous time series (usually Vmem). dim : (batch_size, n_time_steps, 1)
        Kwargs:
            threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

        Returns:
            FloatTensor: Binary prediction results [0., 1., 0., ...] dim : (batch_size, )
        """
        assert signal.size()[2] == 1

        if threshold is not None:
            # If a threshold was defined in the initialization, it will overwrite it
            self.threshold = threshold

        if self.signal_type == "vmem":
            assert (
                self.threshold is not None
            ), "Can't return a prediciton for a signal_type vmem if no threhsold has been specified"
            spikes = (signal >= self.threshold) * 1.0
        elif self.signal_type == "spikes":
            if self.threshold is not None:
                print(
                    "The prediciton will be calculated directly on the spikes, the given threshold will be ignored"
                )
            spikes = signal
        else:
            raise ValueError("Signal type  must be either 'vmem' or 'spikes'")

        print()
        self.n_time_steps = torch.tensor(signal.size()[1])
        self.steps_per_sec = torch.tensor(1 / self.dt)
        sig_length = int(_safe_divide(self.n_time_steps, self.steps_per_sec))
        preds_per_sec = []
        for sec in range(sig_length):
            start = sec * self.steps_per_sec.type(torch.int).item()
            end = start + self.steps_per_sec.type(torch.int).item()
            current_spikes = spikes[:, start:end, :]
            spike_sum = torch.sum(current_spikes, dim=1)  # batch_size x n_classes
            preds_per_sec.append(torch.clamp(spike_sum, 0, 1).squeeze())

        return torch.stack(preds_per_sec)  # batch_size


class BinarySamplePrediction_with_delay(BinarySamplePrediction):
    """Computes the binary classification decision of the network over the entire sample. I.e. the
    output is a single decision without time dimension.

    Args:
        signal_delay (int): is set to an int value > 0 in case the target stimulus is presented with a delay,

    Returns:

        1 : if neuron fires at least once
        0 : if the neuron is silent.
    """

    def __init__(self, signal_delay: int = 0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.signal_delay = signal_delay

    def __call__(
        self, signal: FloatTensor, threshold: Optional[float] = None
    ) -> FloatTensor:
        assert signal.size()[2] == 1

        if threshold is not None:
            # If a threshold was defined in the initialization, it will overwrite it
            self.threshold = threshold

        if self.signal_type == "vmem":
            assert (
                self.threshold is not None
            ), "Can't return a prediciton for a signal_type vmem if no threhsold has been specified"
            spikes = (signal >= self.threshold) * 1.0
        elif self.signal_type == "spikes":
            if self.threshold is not None:
                print(
                    "The prediciton will be calculated directly on the spikes, the given threshold will be ignored"
                )
            spikes = signal
        else:
            raise ValueError("Signal type  must be either 'vmem' or 'spikes'")

        before_onset = torch.sum(
            spikes[:, 0 : self.signal_delay, :], dim=1
        )  # batch_size x n_classes
        after_onset = torch.sum(
            spikes[:, self.signal_delay :, :], dim=1
        )  # batch_size x n_classes

        spiked_before = torch.squeeze(torch.clamp(before_onset, 0, 1))
        spiked_after = torch.squeeze(torch.clamp(after_onset, 0, 1))

        return torch.stack((spiked_before, spiked_after), dim=0)  # batch_size



class NonBinarySamplePrediction(Predict):
    """Computes the binary classification decision of the network over the entire sample. I.e. the
    output is a single decision without time dimension.

    Args:
        signal_type (str): 'spikes' or 'vmem', prediction is done based on one of these output signal types
        threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

    Returns:

        1 : if neuron fires at least once
        0 : if the neuron is silent.
    """

    def __init__(self, signal_type: str, threshold: Optional[float] = None, num_class: int = 4):
        self.signal_type = signal_type
        self.threshold = threshold
        self.num_classes = num_class

    def __call__(
        self, signal: FloatTensor, threshold: Optional[float] = None
    ) -> FloatTensor:
        """Computes the prediction.

        Args:
            signal (FloatTensor): continuous time series (usually Vmem). dim : (batch_size, n_time_steps, 1)
        Kwargs:
            threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

        Returns:
            FloatTensor: Binary prediction results [0., 1., 0., ...] dim : (batch_size, )
        """
        # assert signal.size()[2] == 1

        if threshold is not None:
            # If a threshold was defined in the initialization, it will overwrite it
            self.threshold = threshold

        if self.signal_type == "vmem":
            assert (
                self.threshold is not None
            ), "Can't return a prediciton for a signal_type vmem if no threhsold has been specified"
            spikes = (signal >= self.threshold) * 1.0
        elif self.signal_type == "spikes":
            if self.threshold is not None:
                print(
                    "The prediciton will be calculated directly on the spikes, the given threshold will be ignored"
                )
            spikes = signal
        else:
            raise ValueError("Signal type  must be either 'vmem' or 'spikes'")

        # spike_sum = torch.sum(spikes, dim=1)  # batch_size x n_classes

        spiked_ = torch.sum(spikes, dim=1)  # batch_size x n_classes
        # print()
        # print(spiked_)
        # print(spiked_.shape)
        # print(torch.argmax(spiked_, axis= 1))
        pred = torch.argmax(spiked_, axis= 1)

        pred_one_hot = F.one_hot(torch.tensor(pred), num_classes=self.num_classes).to(torch.float32)


        # spiked_or_not = torch.clamp(spike_sum, 0, 1)
        # return torch.squeeze(spiked_or_not)  # batch_size
        return torch.squeeze(pred_one_hot)  # batch_size

