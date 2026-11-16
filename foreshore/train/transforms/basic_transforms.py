import numpy as np
from dataclasses import dataclass

__all__ = [
    "RobustAmplitudeScale",
    "AmplitudeScale",
    "SwapAxes",
    "LabelMapping",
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

    def __post_init__(self):
        if not 0 <= self.outlier_percent < 1:
            raise ValueError("outlier_percent must be in the range [0, 1).")

    def __call__(self, data: np.ndarray) -> np.ndarray:
        if data.size == 0:
            return data

        sorted_amplitudes = np.sort(np.abs(data.ravel()))
        max_amplitude = sorted_amplitudes[-1]

        # Preserve silent input and avoid division by zero.
        if max_amplitude == 0:
            return data

        # Keep the index valid when outlier_percent is zero.
        robust_amplitude_index = min(
            int(len(sorted_amplitudes) * (1 - self.outlier_percent)),
            len(sorted_amplitudes) - 1,
        )
        robust_amplitude = sorted_amplitudes[robust_amplitude_index]

        # Fall back to peak scaling when the robust reference is zero.
        if robust_amplitude == 0:
            robust_amplitude = max_amplitude

        return data / robust_amplitude * self.max_robust_amplitude


@dataclass
class AmplitudeScale:
    """
    Normalizes the signal to the maximum amplitude value,
    for which AFE filters operates correctly

    The default value for max_amplitude (158e-3) is determined by the hardware specifications
    and the filter parameters of Xylo AFE.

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

    mapping: list

    def __post_init__(self):
        mapping = np.asarray(self.mapping)

        if mapping.ndim != 2 or mapping.shape[1] != 2:
            raise ValueError(
                "mapping must contain rows of [original_label, new_label]."
            )

        original_labels = mapping[:, 0]

        if np.unique(original_labels).size != original_labels.size:
            raise ValueError("Original labels in the first column must be unique.")

        self.mapping = mapping

    def __call__(self, label: int) -> int:
        matches = np.flatnonzero(self.mapping[:, 0] == label)

        if matches.size == 0:
            raise ValueError(
                f"A mapping for the current label {label} is not specified."
            )

        return self.mapping[matches[0], 1]
