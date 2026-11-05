import pytest
import torch
from foreshore.training_testing.predictions import PredictOnlyActive, PredictMostActive


@pytest.fixture
def activity():
    # Four timesteps, three neurons per sample.
    return torch.tensor(
        [
            # No activity -> silence.
            [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            # Only neuron 0 is active.
            [[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]],
            # Only neuron 1 is active.
            [[0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]],
            # Only neuron 2 is active.
            [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 0]],
            # Multiple active neurons; neuron 0 has a unique maximum.
            [[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]],
            # Neurons 0 and 1 tie for maximum activity.
            [[1, 1, 0], [1, 1, 0], [0, 0, 1], [0, 0, 0]],
            # All three neurons tie.
            [[1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            # Neuron 2 wins; neurons 0 and 1 tie below the maximum.
            [[1, 1, 1], [0, 0, 1], [0, 0, 1], [0, 0, 0]],
        ],
        dtype=torch.float32,
    )


@pytest.mark.parametrize("signal_type", ["spikes", "vmem"])
def test_predict_only_active(activity, signal_type):
    """
    Returns the active neuron’s index when exactly one fires,
    3 for silence, and 4 when multiple neurons fire.
    Tests both spikes and membrane potentials.
    """
    threshold = 2.0
    signal = activity * threshold if signal_type == "vmem" else activity

    predictor = PredictOnlyActive(
        signal_type=signal_type,
        threshold=threshold if signal_type == "vmem" else None,
    )

    prediction = predictor(signal)
    expected = torch.tensor([3, 0, 1, 2, 4, 4, 4, 4])

    assert prediction.shape == (8,)
    assert torch.equal(prediction, expected)


@pytest.mark.parametrize("signal_type", ["spikes", "vmem"])
def test_predict_most_active(activity, signal_type):
    """
    Returns the neuron with the highest activity, 3 for silence, and 4 for a tied maximum.
    A tie between less active neurons does not prevent a unique winner.
    """
    threshold = 2.0
    signal = activity * threshold if signal_type == "vmem" else activity

    predictor = PredictMostActive(
        signal_type=signal_type,
        num_class=3,
        threshold=threshold if signal_type == "vmem" else None,
    )

    prediction = predictor(signal)
    expected = torch.tensor([3, 0, 1, 2, 0, 4, 4, 2])

    assert prediction.shape == (8,)
    assert torch.equal(prediction, expected)


@pytest.mark.parametrize("signal_type", ["spikes", "vmem"])
def test_predict_most_active_one_hot(activity, signal_type):
    """
    Checks the same decisions as above, encoded as five-element one-hot vectors,
    including dedicated positions for silence and ties.
    """
    threshold = 2.0
    signal = activity * threshold if signal_type == "vmem" else activity

    predictor = PredictMostActive(
        signal_type=signal_type,
        num_class=3,
        threshold=threshold if signal_type == "vmem" else None,
        one_hot=True,
    )

    prediction = predictor(signal)
    expected = torch.tensor(
        [
            [0, 0, 0, 1, 0],  # Silence.
            [1, 0, 0, 0, 0],  # Neuron 0.
            [0, 1, 0, 0, 0],  # Neuron 1.
            [0, 0, 1, 0, 0],  # Neuron 2.
            [1, 0, 0, 0, 0],  # Unique maximum at neuron 0.
            [0, 0, 0, 0, 1],  # Two-way tie.
            [0, 0, 0, 0, 1],  # Three-way tie.
            [0, 0, 1, 0, 0],  # Unique maximum at neuron 2.
        ],
        dtype=torch.float32,
    )

    assert prediction.shape == (8, 5)
    assert prediction.dtype == torch.float32
    assert torch.equal(prediction, expected)


@pytest.fixture(params=["only_active", "most_active"])
def make_predictor(request):
    def factory(signal_type, threshold=None):
        if request.param == "only_active":
            return PredictOnlyActive(
                signal_type=signal_type,
                threshold=threshold,
            )

        return PredictMostActive(
            signal_type=signal_type,
            num_class=3,
            threshold=threshold,
        )

    return factory


def test_vmem_threshold_boundary(make_predictor):
    """
    Checks that values below the threshold are inactive, while values equal to or above it are active.
    """
    signal = torch.zeros(3, 4, 3)
    signal[0, 0, 0] = 1.99  # Below threshold.
    signal[1, 1, 1] = 2.00  # Exactly at threshold.
    signal[2, 2, 2] = 2.01  # Above threshold.

    predictor = make_predictor("vmem", threshold=2.0)
    prediction = predictor(signal)

    assert torch.equal(prediction, torch.tensor([3, 1, 2]))


def test_vmem_counts_threshold_crossings_not_amplitude():
    """
    Confirms that the winner depends on how many timesteps
    reach the threshold—not how large the membrane potential becomes.
    """
    signal = torch.zeros(2, 4, 3)

    # Neuron 0 has greater amplitude, but neuron 1 reaches threshold more often.
    signal[0, 0, 0] = 100.0
    signal[0, :3, 1] = 2.0

    signal[1, 0, 1] = 100.0
    signal[1, :3, 2] = 2.0

    predictor = PredictMostActive(
        signal_type="vmem",
        num_class=3,
        threshold=2.0,
    )

    assert torch.equal(predictor(signal), torch.tensor([1, 2]))


def test_call_time_threshold_overrides_initial_threshold(make_predictor):
    """
    Checks that supplying a new threshold during prediction overrides the initialization threshold.
    """
    signal = torch.zeros(3, 4, 3)
    signal[0, 0, 0] = 2.0
    signal[1, 0, 1] = 2.0
    signal[2, 0, 2] = 2.0

    predictor = make_predictor("vmem", threshold=3.0)

    assert torch.equal(predictor(signal), torch.tensor([3, 3, 3]))
    assert torch.equal(
        predictor(signal, threshold=2.0),
        torch.tensor([0, 1, 2]),
    )


def test_vmem_threshold_can_be_supplied_at_call_time(make_predictor):
    """
    Checks that a threshold can be supplied during prediction even when none was provided at initialization.
    """
    signal = torch.zeros(3, 4, 3)
    signal[0, 0, 0] = 2.0
    signal[1, 0, 1] = 2.0
    signal[2, 0, 2] = 2.0

    predictor = make_predictor("vmem")

    assert torch.equal(
        predictor(signal, threshold=2.0),
        torch.tensor([0, 1, 2]),
    )


def test_vmem_requires_threshold(make_predictor):
    """
    Expects `AssertionError` when membrane potentials are supplied without any threshold.
    """
    predictor = make_predictor("vmem")

    with pytest.raises(AssertionError):
        predictor(torch.zeros(3, 4, 3))


def test_invalid_signal_type_raises_value_error(make_predictor):
    """
    Expects `ValueError` for an unsupported signal type.
    """
    predictor = make_predictor("invalid")

    with pytest.raises(ValueError, match="Signal type"):
        predictor(torch.zeros(3, 4, 3))


def test_spike_input_ignores_threshold(make_predictor):
    """
    Confirms that already-encoded spike inputs are used directly, regardless of the threshold setting.
    """
    signal = torch.zeros(3, 4, 3)
    signal[0, 0, 0] = 1.0
    signal[1, 0, 1] = 1.0
    signal[2, 0, 2] = 1.0

    predictor = make_predictor("spikes", threshold=100.0)

    assert torch.equal(predictor(signal), torch.tensor([0, 1, 2]))
