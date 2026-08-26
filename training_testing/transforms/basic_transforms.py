from dataclasses import dataclass
import librosa
import torch
import numpy as np
from typing import List

__all__ = [
    "RobustAmplitudeScale",
    "AmplitudeScale",
    "SwapAxes",
    "LabelMapping",
    "LabelExtension",
]
@dataclass
class RobustAmplitudeScale:
    """ this transform normalizes the maximum amplitude of the input signal while eliminating
        the outliers, to make that some very large outlier samples do not attenuate the majority
        of the samples.

        Paremeters:
            max_robust_amplitude (float): maximum amplitude of non-outlier samples of the signal after robust scaling.
            outlier_percent (float, optional): percentage of the outlier in the data. Defaults to 0.01.
        Args:
            data (np.ndarray): input single- or multi-channel signal.

        Returns:
            np.ndarray: scaled version of the signal.    
    """
    max_robust_amplitude: float = 158e-3
    outlier_percent: float = 0.01

    def __call__(self, data: np.ndarray) -> np.ndarray:

        sorted_amplitudes = np.sort(np.abs(data.ravel()))

        robsut_amplitude_index = int(
            len(sorted_amplitudes) * (1 - self.outlier_percent)
        )
        robust_amplitude = sorted_amplitudes[robsut_amplitude_index]

        if robust_amplitude == 0:
            # input signal consists of just outlier section
            # then: try to limit the amplitude of the outlier
            return data / np.max(np.abs(data.ravel())) * self.max_robust_amplitude

        return data / robust_amplitude * self.max_robust_amplitude


@dataclass
class AmplitudeScale:

    """ this transform normalizes the maximum amplitude of the input signal.

        Args:
            data (np.ndarray): input single- or multi-channel signal.

        Returns:
            np.ndarray: scaled version of the signal.
    """

    max_amplitude: float = 158e-3

    def __call__(self, data: np.ndarray) -> np.ndarray:
        

        max_data_amplitude = np.max(np.abs(data.ravel()))

        if max_data_amplitude == 0:
            max_data_amplitude = 1.0

        return data / max_data_amplitude * self.max_amplitude

@dataclass
class SwapAxes:
    ax1: int = 0
    ax2: int = 1

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return np.swapaxes(data, self.ax1, self.ax2)

@dataclass
class LabelMapping:
    
    """
    This transform takes an array as input, this array has as many rows as labels in the dataset
    The first column contains the label returned by the dataset and the second the new label

    Args:
        label (int): input label
        mapping (np.ndarray): label mapping from dataset to new labels

    Returns:
        new_label (int): new labels return by the dataloader
    """

    mapping:list

    def __call__(self, label: int) -> int:

        try:
            mapping = np.array(self.mapping)
            label_location = np.where(label == mapping[:,0])[0][0]
            new_label = mapping[label_location,1]
        except:
            raise ValueError(f"A mapping for the current label {label} is not specified")
        
        return new_label
@dataclass
class LabelExtension:
    """
    This class extends the label of data samples according to the applied augmentation.
    For instance for an augmented sample with:
    1 sec leading noise + 3 sec audio sample + 1 sec trainling noise it returns: [0, 1,1,1,0]
    Args:
        sample_length (int): length of original audio sample in seconds 
        lead_noise_length (int): length of leading noise in seconds
        trail_noise_length (int): length of trailing noise in seconds
        aug (str) : type of augmentation applied on the sample

    Returns List[int] : a list representing label per second for augmented sample

    """   
    sample_length : int 
    lead_noise_length : int = 1
    trail_noise_length : int = 1
    aug : str = "two_sided_noise"

    def __call__(self, label: int) ->List[int]:
        if self.aug == "two_sided_noise":
            lead_label = torch.tensor([0 for i in range(self.lead_noise_length)])
            sample_label =  torch.tensor([int(label) for i in range(self.sample_length)])
            trail_label =  torch.tensor([0 for i in range(self.trail_noise_length)])
            extended_label = torch.concat((lead_label, sample_label, trail_label))
        return extended_label
