import numpy as np
from dataclasses import dataclass

__all__ = [
    "RobustAmplitudeScale",
    "AmplitudeScale",
    "SwapAxes",
    "LabelMapping",
    "LabelExtension",
]
@dataclass
class RobustAmplitudeScale:
    """ 
    Normalizes the maximum amplitude of the input signal while eliminating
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
    """ 
    Normalizes the maximum amplitude of the input signal.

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
    """
    Swaps axes on the data
    """
    ax1: int = 0
    ax2: int = 1

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return np.swapaxes(data, self.ax1, self.ax2)

@dataclass
class LabelMapping:
    """
    Takes an array as input, this array has as many rows as labels in the dataset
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

