import torch
import torch.nn.functional as F
from torch import FloatTensor
from typing import Optional

__all__ = ["PredictOnlyActive", "PredictMostActive"]

class Predict:
    def __call__(self, signal: FloatTensor) -> FloatTensor:
        pass

class PredictOnlyActive(Predict):
    """create prediction for multiple output neuron, the neuron that fires wins if it's the only
    neuron that fires if no neuron fires a class with label n_classes + 1 is predicted if more than
    one neuron fires a class with label n_classes + 2 is predicted.

    * [ ] TODO : argmax is not gradient friendly, don't we need gradient afterwards?
    * [ ] TODO : explain additional classes and parametrize.
    * [ ] TODO : `spike_sum[spike_sum > 0] = 1` is the same as clipping, test if it brings any computational improvement
      * Possible only after unit tests are implemented
    """

    def __init__(self, signal_type: str, threshold: Optional[float] = None):
        self.signal_type = signal_type
        self.threshold = threshold
        self.additional_classes = 2

    def __call__(
        self, signal: FloatTensor, threshold: Optional[float] = None
    ) -> FloatTensor:
        
        """Computes the prediction.

        Args:
            signal (FloatTensor): continuous time series (usually Vmem). dim : (batch_size, n_time_steps, number_classes)
        Kwargs:
            threshold (float): the signal is thresholded at this value, all values above are interpreted as spikes (1) and zero otherwise

        Returns:
            FloatTensor: prediction results [0., 1., 0., ...] dim : (batch_size, )
        """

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
        # sum activity of neurons over time (batch_size x n_classes)
        spike_sum = torch.sum(spikes, dim=1)
        # mark if neuron was active at any time step
        spike_sum[spike_sum > 1] = 1
        spike_sum_all_neurons = torch.sum(spike_sum, dim=1)
        pred = spike_sum.argmax(1)
        # if no neurons spikes predicted class n_classes+1
        pred[spike_sum_all_neurons == 0] = signal.size()[-1] + 1
        # if more than one neurons spikes predicted class n_classes+2
        pred[spike_sum_all_neurons > 1] = signal.size()[-1] + 2
        return pred


class PredictMostActive(Predict):
    """predict class whose signal reaches threshold most often if no neuron fires a class with
    label n_classes + 1 is predicted if there are two neurons with the highest activity a class
    with label n_classes + 2 is predicted.

    * [ ] TODO : Indices are not gradient friendly, if we need gradient we should not rely on this.
    * [ ] TODO : explain additional classes and parametrize.
    """

    def __init__(self, signal_type: str, num_class: int, threshold: Optional[float] = None, one_hot = False):
        self.signal_type = signal_type
        self.num_classes = num_class
        self.threshold = threshold
        self.one_hot = one_hot
        self.additional_classes = 2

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
        
        # sum activity of neurons over time (batch_size x n_classes)
        spike_sum = torch.sum(spikes, dim=1)
        spike_sum_all_neurons = torch.sum(spike_sum, dim=1)
        maxima = spike_sum.max(1)
        pred, values = maxima.indices, maxima.values
        # set activity of most active neuron to zero
        spike_sum[torch.arange(spike_sum.size()[0]).long(), pred] = 0
        # get second most active neurons
        maxima = spike_sum.max(1)
        pred_2nd, values_2nd = maxima.indices, maxima.values
        # if second most active neuron is as active as most active neuron pick n_classes+2
        pred[values == values_2nd] = signal.size()[-1] + 1
        # if no neurons spikes predicted class n_classes+1
        pred[spike_sum_all_neurons == 0] = signal.size()[-1]
      
        if self.one_hot:
            pred_one_hot = F.one_hot(pred, num_classes=self.num_classes + self.additional_classes).to(torch.float32)
            pred = torch.squeeze(pred_one_hot)

        return pred