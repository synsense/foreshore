import pytest
import torch
from foreshore.training_testing.predictions import (
    BinarySamplePrediction,
    BinaryMultiThresholdPrediction,
    BinarySamplePrediction_PerSecond,
    BinarySamplePrediction_with_delay,
)


def test_binary_sample_prediction():

    batch = 393
    time = 680
    channel = 1
    th = 0.51

    test_prediction = torch.randint(0, 2, size=(batch,))
    vmem = torch.zeros(batch, time, channel)
    vmem[test_prediction == 1, 6, 0] = th

    pred = BinarySamplePrediction(signal_type="vmem", threshold=th)
    prediction = pred(vmem)

    assert torch.allclose(prediction.detach().long(), test_prediction)


def test_binary_multi_threshold_prediction():
    """
    Applies three thresholds to four samples and checks that each sample activates only the
    thresholds it reaches, including exact equality.
    """
    signal = torch.zeros(4, 10, 1)
    signal[:, 6, 0] = torch.tensor([0.0, 0.25, 0.5, 0.75])

    predictor = BinaryMultiThresholdPrediction(monitored_thresholds=[0.25, 0.5, 0.75])
    prediction = predictor(signal)

    expected = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )

    assert prediction.shape == (4, 3)
    assert torch.equal(prediction, expected)


@pytest.mark.parametrize("signal_type", ["vmem", "spikes"])
def test_binary_prediction_per_second(signal_type):
    """
    Checks that activity is detected separately in each one-second window.
    Runs for both membrane potentials and spikes, and verifies output shape (seconds, batch).
    """
    threshold = 0.5
    amplitude = threshold if signal_type == "vmem" else 1.0

    # Three seconds, with four timesteps per second.
    signal = torch.zeros(4, 12, 1)
    signal[0, 0, 0] = amplitude
    signal[1, 4, 0] = amplitude
    signal[2, 11, 0] = amplitude
    signal[3, :, 0] = amplitude

    predictor = BinarySamplePrediction_PerSecond(
        signal_type=signal_type,
        dt=0.25,
        threshold=threshold if signal_type == "vmem" else None,
    )
    prediction = predictor(signal)

    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ]
    )

    assert prediction.shape == (3, 4)
    assert torch.equal(prediction, expected)


def test_binary_prediction_per_second_discards_partial_second():
    """
    Places spikes only in the incomplete final second and verifies that this portion is ignored.
    """
    signal = torch.zeros(3, 10, 1)

    # Only the incomplete final second contains activity.
    signal[:, 8:, 0] = 1.0

    predictor = BinarySamplePrediction_PerSecond(
        signal_type="spikes",
        dt=0.25,
    )
    prediction = predictor(signal)

    assert prediction.shape == (2, 3)
    assert torch.equal(prediction, torch.zeros(2, 3))


@pytest.mark.parametrize("signal_type", ["vmem", "spikes"])
def test_binary_prediction_with_delay(signal_type):
    """
    Checks activity before and after the delay, including samples active in both periods or neither.
    Activity exactly at the delay belongs to the after period.
    """
    threshold = 0.5
    amplitude = threshold if signal_type == "vmem" else 1.0

    signal = torch.zeros(4, 10, 1)
    signal[0, 3, 0] = amplitude  # Before onset only.
    signal[1, 4, 0] = amplitude  # Exactly at onset.
    signal[2, [2, 7], 0] = amplitude  # Before and after onset.
    # Sample 3 remains silent.

    predictor = BinarySamplePrediction_with_delay(
        signal_delay=4,
        signal_type=signal_type,
        threshold=threshold if signal_type == "vmem" else None,
    )
    prediction = predictor(signal)

    expected = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
        ]
    )

    assert prediction.shape == (2, 4)
    assert torch.equal(prediction, expected)


@pytest.mark.parametrize("signal_delay", [0, 10])
def test_binary_prediction_with_delay_at_sample_boundaries(signal_delay):
    """
    Checks delays at the start and end of the signal.
    The empty period must return zeros; the period containing activity must return ones.
    """
    signal = torch.ones(3, 10, 1)

    predictor = BinarySamplePrediction_with_delay(
        signal_delay=signal_delay,
        signal_type="spikes",
    )
    prediction = predictor(signal)

    expected = (
        torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        if signal_delay == 0
        else torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    )

    assert prediction.shape == (2, 3)
    assert torch.equal(prediction, expected)


@pytest.mark.parametrize(
    "predictor_class, kwargs",
    [
        (BinarySamplePrediction_PerSecond, {"dt": 0.25}),
        (BinarySamplePrediction_with_delay, {"signal_delay": 4}),
    ],
)
def test_binary_predictors_threshold_override(predictor_class, kwargs):
    """
    Checks that passing a threshold during prediction replaces the initialization threshold,
    changes predictions accordingly, and updates the stored threshold.
    """
    signal = torch.zeros(3, 8, 1)
    signal[:, 5, 0] = 0.5

    predictor = predictor_class(
        signal_type="vmem",
        threshold=0.75,
        **kwargs,
    )

    initial_prediction = predictor(signal)
    overridden_prediction = predictor(signal, threshold=0.5)

    expected_initial = torch.zeros(2, 3)
    expected_overridden = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )

    assert torch.equal(initial_prediction, expected_initial)
    assert torch.equal(overridden_prediction, expected_overridden)
    assert predictor.threshold == 0.5


@pytest.mark.parametrize(
    "predictor_class, kwargs",
    [
        (BinarySamplePrediction_PerSecond, {"dt": 0.25}),
        (BinarySamplePrediction_with_delay, {"signal_delay": 4}),
    ],
)
def test_binary_predictors_vmem_requires_threshold(predictor_class, kwargs):
    """
    Verifies that predicting from membrane potentials without a threshold raises AssertionError.
    """
    predictor = predictor_class(signal_type="vmem", **kwargs)

    with pytest.raises(AssertionError):
        predictor(torch.zeros(3, 8, 1))


@pytest.mark.parametrize(
    "predictor_class, kwargs",
    [
        (BinarySamplePrediction_PerSecond, {"dt": 0.25}),
        (BinarySamplePrediction_with_delay, {"signal_delay": 4}),
    ],
)
def test_binary_predictors_reject_invalid_signal_type(predictor_class, kwargs):
    """
    Verifies that an unsupported signal type raises ValueError.
    """
    predictor = predictor_class(signal_type="invalid", **kwargs)

    with pytest.raises(ValueError, match="Signal type"):
        predictor(torch.zeros(3, 8, 1))


@pytest.mark.parametrize(
    "predictor_class, kwargs",
    [
        (
            BinaryMultiThresholdPrediction,
            {"monitored_thresholds": [0.25, 0.5]},
        ),
        (
            BinarySamplePrediction_PerSecond,
            {"signal_type": "spikes", "dt": 0.25},
        ),
        (
            BinarySamplePrediction_with_delay,
            {"signal_type": "spikes", "signal_delay": 4},
        ),
    ],
)
def test_binary_predictors_reject_multiple_channels(predictor_class, kwargs):
    """
    Verifies that these binary predictors reject inputs containing more than one output channel.
    """
    predictor = predictor_class(**kwargs)

    with pytest.raises(AssertionError):
        predictor(torch.zeros(3, 8, 2))
