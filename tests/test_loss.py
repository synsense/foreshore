import pytest
import torch
import torch.nn.functional as F

from foreshore.tratraining_testing.loss import (
    BinaryPeakLoss,
    PeakLoss,
    VmemLoss,
    SpikeLoss,
    MultilabelBinaryPeakLoss,
    BinaryLatencyControlPeakLoss,
)


def compute_loss(criterion, output, target):
    return criterion(
        data=None,
        output=output,
        preds=None,
        target=target,
        model=None,
    )


def assert_scalar_loss(actual, expected):
    assert actual.ndim == 0
    assert torch.isfinite(actual)
    torch.testing.assert_close(actual, actual.new_tensor(expected))


# ----------------------------- BinaryPeakLoss ----------------------------- #


def test_binary_peak_loss_weighted_components():
    """
    Checks the positive peak-average penalty and weighted negative-sample penalty against a hand-calculated result.
    """
    output = torch.tensor(
        [
            [[0.0], [2.0], [1.0], [0.0]],
            [[1.0], [-1.0], [1.0], [-1.0]],
        ]
    )
    target = torch.tensor([1, 0])
    criterion = BinaryPeakLoss(max_interval=2, weight_nontarget=3.0)

    # Positive peak average: (2 + 1) / 2 = 1.5 -> zero error.
    # Negative MSE: 1 -> weighted penalty 3.
    assert_scalar_loss(compute_loss(criterion, output, target), 3.0)


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([1, 1], 2.25),
        ([0, 0], 0.0),
    ],
)
def test_binary_peak_loss_single_group_batches(labels, expected):
    """
    Checks batches containing only positive samples or only negative samples.
    """
    output = torch.zeros(2, 4, 1)
    criterion = BinaryPeakLoss(max_interval=2, weight_nontarget=2.0)

    assert_scalar_loss(
        compute_loss(criterion, output, torch.tensor(labels)),
        expected,
    )


@pytest.mark.parametrize(
    "values, max_interval, expected",
    [
        ([0.0, 0.0, 0.0, 2.0, 1.0], 4, 0.0),
        ([0.0, 0.0, 2.0], 4, 0.25),
    ],
)
def test_binary_peak_loss_restarts_at_peak(values, max_interval, expected):
    """
    Confirms that averaging restarts at the peak when it reaches the sequence end, including a peak at the last timestep.
    """
    output = torch.tensor(values).reshape(1, -1, 1)
    target = torch.tensor([1])
    criterion = BinaryPeakLoss(
        max_interval=max_interval,
        weight_nontarget=1.0,
    )

    assert_scalar_loss(compute_loss(criterion, output, target), expected)


def test_binary_peak_loss_group_means_ignore_group_size():
    """
    Checks that repeating identical negative samples does not change their group’s mean contribution.
    """
    positive = torch.zeros(1, 4, 1)
    negative = torch.ones(1, 4, 1)
    criterion = BinaryPeakLoss(max_interval=1, weight_nontarget=2.0)

    balanced = compute_loss(
        criterion,
        torch.cat([positive, negative]),
        torch.tensor([1, 0]),
    )
    unbalanced = compute_loss(
        criterion,
        torch.cat([positive, negative.repeat(5, 1, 1)]),
        torch.tensor([1, 0, 0, 0, 0, 0]),
    )

    assert_scalar_loss(balanced, 4.25)
    torch.testing.assert_close(unbalanced, balanced)


# -------------------------------- PeakLoss -------------------------------- #


def test_peak_loss_sums_all_nontarget_neurons():
    """
    Confirms that penalties from all non-target neurons are summed and weighted.
    """
    output = torch.ones(2, 4, 3)
    target = torch.tensor([0, 2])
    output[0, :, 0] = 1.5
    output[1, :, 2] = 1.5

    criterion = PeakLoss(
        max_interval=2,
        weight_nontarget=3.0,
        n_classes=3,
    )

    # Target loss: 0. Two non-target penalties of 1, each weighted by 3.
    assert_scalar_loss(compute_loss(criterion, output, target), 6.0)


def test_peak_loss_penalizes_nontarget_outside_peak_window():
    """
    Checks that non-target activity is penalized even outside the target’s peak window.
    """
    output = torch.zeros(2, 4, 3)
    target = torch.tensor([0, 2])

    output[0, 1:3, 0] = 1.5
    output[1, 1:3, 2] = 1.5

    # Activity outside the target peak window must still be penalized.
    output[:, 0, 1] = 2.0

    criterion = PeakLoss(
        max_interval=2,
        weight_nontarget=1.0,
        n_classes=3,
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 1.0)


def test_peak_loss_one_hot_matches_class_indices():
    """
    Confirms that equivalent one-hot targets and class-index targets produce the same loss.
    """
    output = torch.tensor(
        [
            [[2.0, 0.5, 0.0], [1.0, 0.0, 0.5]],
            [[0.0, 0.5, 2.0], [0.5, 0.0, 1.0]],
        ]
    )
    target = torch.tensor([0, 2])

    indexed = PeakLoss(2, 0.5, 3, one_hot=False)
    one_hot = PeakLoss(2, 0.5, 3, one_hot=True)

    indexed_loss = compute_loss(indexed, output, target)
    one_hot_loss = compute_loss(
        one_hot,
        output,
        F.one_hot(target, num_classes=3),
    )

    assert_scalar_loss(indexed_loss, 0.125)
    torch.testing.assert_close(one_hot_loss, indexed_loss)


# -------------------------------- VmemLoss -------------------------------- #


def test_vmem_loss_weighted_components():
    """
    Checks reaction, post-reaction, and non-target contributions, while confirming early target activity is ignored.
    """
    output = torch.ones(2, 6, 3)
    target = torch.tensor([0, 2])

    for batch, label in enumerate(target.tolist()):
        output[batch, :2, label] = 100.0  # Early target activity is ignored.
        output[batch, 2:4, label] = 1.0
        output[batch, 4:, label] = 0.5

    criterion = VmemLoss(
        reaction_window=[2, 4],
        weight_target_post_reaction=2.0,
        weight_nontarget=3.0,
        n_classes=3,
    )

    # Reaction: 0.25; post: 2 * 1; non-target: 3 * (1 + 1).
    assert_scalar_loss(compute_loss(criterion, output, target), 8.25)


@pytest.mark.parametrize("start", [0, 2])
def test_vmem_loss_without_post_reaction_window(start):
    """
    Checks a reaction window ending at the sequence boundary, with no post-reaction term.
    """
    output = torch.zeros(2, 4, 3)
    target = torch.tensor([0, 2])

    for batch, label in enumerate(target.tolist()):
        output[batch, :start, label] = 100.0
        output[batch, start:, label] = 1.5

    criterion = VmemLoss(
        reaction_window=[start, 4],
        weight_target_post_reaction=2.0,
        weight_nontarget=1.0,
        n_classes=3,
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 0.0)


# -------------------------------- SpikeLoss ------------------------------- #


def test_spike_loss_weighted_components():
    """
    Checks the weighted penalties based on average spike activity, including a nonzero desired non-target rate.
    """
    output = torch.zeros(2, 6, 3)
    target = torch.tensor([0, 2])

    for batch, label in enumerate(target.tolist()):
        output[batch, :2, label] = 1.0  # Early target spikes are ignored.
        output[batch, 2:4, label] = torch.tensor([1.0, 0.0])
        output[batch, 4:, label] = 1.0

    criterion = SpikeLoss(
        reaction_window=[2, 4],
        spike_probability_target=0.5,
        spike_probability_nontarget=0.25,
        weight_target_post_reaction=2.0,
        weight_nontarget=3.0,
        n_classes=3,
    )

    # Reaction: 0; post: 2 * 0.25; non-target: 3 * (0.0625 + 0.0625).
    assert_scalar_loss(compute_loss(criterion, output, target), 0.875)


def test_spike_loss_matches_average_rate_not_exact_timing():
    """
    Confirms that different spike timings produce zero loss when they achieve the desired average rate.
    """
    output = torch.zeros(2, 4, 2)
    target = torch.tensor([0, 1])

    output[0, :, 0] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    output[1, :, 1] = torch.tensor([0.0, 1.0, 0.0, 1.0])

    criterion = SpikeLoss(
        reaction_window=[0, 4],
        spike_probability_target=0.5,
        spike_probability_nontarget=0.0,
        weight_target_post_reaction=1.0,
        weight_nontarget=1.0,
        n_classes=2,
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 0.0)


# ------------------------ MultilabelBinaryPeakLoss ------------------------- #


def make_multilabel_loss(two_sided, max_interval=2):
    return MultilabelBinaryPeakLoss(
        dt=0.5,
        max_interval=max_interval,
        weight_nontarget=2.0,
        weight_nontarget_noise=3.0,
        audio_length=2,
        noise_length=1,
        two_sided=two_sided,
    )


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("positive_index", [0, 1])
def test_multilabel_loss_seconds_labels_and_weighted_segments(
    two_sided,
    positive_index,
):
    """
    Checks one-label-per-second targets against finer-resolution outputs,
    weighted audio/noise penalties, both noise layouts, and both sample orders.
    """
    # Output: two timesteps per second.
    # Target: one label per second.
    total_seconds = 4 if two_sided else 3
    output = torch.zeros(2, total_seconds * 2, 1)
    target = torch.zeros(2, total_seconds, dtype=torch.long)

    negative_index = 1 - positive_index

    output[:, :2, 0] = 1.0
    output[positive_index, 2:6, 0] = 1.0
    output[negative_index, 2:6, 0] = 2.0

    # Audio occupies seconds 1 and 2; a positive label in either is sufficient.
    target[positive_index, 2] = 1

    # Labels outside the audio period must not determine audio classification.
    target[negative_index, 0] = 1

    if two_sided:
        output[:, 6:, 0] = 2.0
        target[negative_index, 3] = 1

    criterion = make_multilabel_loss(two_sided)

    # Target: 0.25; negative audio: 2 * 4; leading noise: 3 * 1.
    # Optional trailing noise: 3 * 4.
    expected = 23.25 if two_sided else 11.25
    assert_scalar_loss(compute_loss(criterion, output, target), expected)


@pytest.mark.parametrize("positive", [False, True])
def test_multilabel_loss_single_matching_sample_at_index_zero(positive):
    """
    Checks a matching sample whose batch index is 0, for both positive and negative cases.
    """
    output = torch.zeros(1, 6, 1)
    target = torch.zeros(1, 3, dtype=torch.long)

    if positive:
        target[0, 1] = 1
        expected = 2.25
    else:
        output[:, 2:6, 0] = 1.0
        expected = 2.0

    assert_scalar_loss(
        compute_loss(make_multilabel_loss(False), output, target),
        expected,
    )


def test_multilabel_loss_restarts_at_audio_peak():
    """
    Confirms that peak averaging restarts inside the audio segment when its peak is at the end.
    """
    output = torch.zeros(2, 6, 1)
    target = torch.tensor([[0, 1, 0], [0, 1, 0]])

    # Audio indices are 2:6. Peak is at its final timestep.
    output[:, 5, 0] = 2.0

    criterion = make_multilabel_loss(False, max_interval=4)

    assert_scalar_loss(compute_loss(criterion, output, target), 0.25)


# ----------------------- BinaryLatencyControlPeakLoss --------------------- #


def test_latency_loss_weighted_components():
    """
    Checks pre-reaction suppression, reaction peak activity, post-reaction activity, and weighted negative-sample suppression.
    """
    output = torch.tensor(
        [
            [[1.0], [1.0], [2.0], [1.0], [0.0], [0.0]],
            [[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]],
        ]
    )
    target = torch.tensor([1, 0])

    criterion = BinaryLatencyControlPeakLoss(
        max_interval=2,
        weight_nontarget=2.0,
        reaction_window=[2, 4],
    )

    # Peak: 0; pre: 1; post: 0.25; non-target: 2 * 1.
    assert_scalar_loss(compute_loss(criterion, output, target), 3.25)


@pytest.mark.parametrize("end", [2, 4])
def test_latency_loss_window_starting_at_zero(end):
    """
    Checks that an empty pre-reaction period is skipped safely, with and without a post-reaction period.
    """
    output = torch.zeros(2, 4, 1)
    output[0, :end, 0] = 1.5
    output[0, end:, 0] = 0.5
    target = torch.tensor([1, 0])

    criterion = BinaryLatencyControlPeakLoss(
        max_interval=2,
        weight_nontarget=1.0,
        reaction_window=[0, end],
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 0.0)


def test_latency_loss_all_negative_batch():
    """
    Confirms that an entirely negative batch receives only the weighted suppression penalty.
    """
    output = torch.ones(2, 4, 1)
    target = torch.zeros(2, dtype=torch.long)

    criterion = BinaryLatencyControlPeakLoss(
        max_interval=2,
        weight_nontarget=3.0,
        reaction_window=[1, 3],
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 3.0)


def test_latency_loss_restarts_within_reaction_window():
    """
    Checks that peak averaging restarts within the reaction window rather than reading outside it.
    """
    output = torch.zeros(2, 6, 1)
    output[:, 3, 0] = 2.0
    output[:, 4:, 0] = 0.5
    target = torch.ones(2, dtype=torch.long)

    criterion = BinaryLatencyControlPeakLoss(
        max_interval=4,
        weight_nontarget=1.0,
        reaction_window=[1, 4],
    )

    assert_scalar_loss(compute_loss(criterion, output, target), 0.25)


# ------------------------------ Validation ------------------------------- #

PEAK_FACTORIES = [
    pytest.param(
        lambda interval: BinaryPeakLoss(interval, 1.0),
        id="binary_peak",
    ),
    pytest.param(
        lambda interval: PeakLoss(interval, 1.0, 3),
        id="multiclass_peak",
    ),
    pytest.param(
        lambda interval: make_multilabel_loss(False, interval),
        id="multilabel_peak",
    ),
    pytest.param(
        lambda interval: BinaryLatencyControlPeakLoss(interval, 1.0, [0, 4]),
        id="latency_peak",
    ),
]


@pytest.mark.parametrize("factory", PEAK_FACTORIES)
@pytest.mark.parametrize("invalid_interval", [0, -1, 1.5, True, "2", None])
def test_peak_losses_reject_invalid_max_interval(factory, invalid_interval):
    """
    Rejects zero, negative, non-integer, Boolean, and other invalid averaging-window values across all peak losses.
    """
    with pytest.raises(ValueError, match="max_interval"):
        factory(invalid_interval)


WINDOW_FACTORIES = [
    pytest.param(
        lambda window: VmemLoss(window, 1.0, 1.0, 3),
        id="vmem",
    ),
    pytest.param(
        lambda window: SpikeLoss(window, 0.5, 0.0, 1.0, 1.0, 3),
        id="spike",
    ),
    pytest.param(
        lambda window: BinaryLatencyControlPeakLoss(2, 1.0, window),
        id="latency",
    ),
]


@pytest.mark.parametrize("factory", WINDOW_FACTORIES)
@pytest.mark.parametrize(
    "window",
    [
        [],
        [0],
        [0, 1, 2],
        [-1, 2],
        [2, 2],
        [3, 1],
        [0, 5],
        [0.5, 2],
        [False, 2],
    ],
)
def test_window_losses_reject_invalid_reaction_window(factory, window):
    """
    Rejects malformed, empty, reversed, out-of-bounds, or non-integer reaction windows.
    """
    with pytest.raises(ValueError):
        criterion = factory(window)
        compute_loss(
            criterion,
            torch.zeros(2, 4, 3),
            torch.tensor([0, 1]),
        )


# ------------------------------- Gradients ------------------------------- #


@pytest.mark.parametrize(
    "criterion, shape, target",
    [
        pytest.param(
            BinaryPeakLoss(2, 1.0),
            (2, 6, 1),
            [[1], [0]],
            id="binary_peak",
        ),
        pytest.param(
            PeakLoss(2, 1.0, 3),
            (2, 6, 3),
            [[0], [2]],
            id="multiclass_peak",
        ),
        pytest.param(
            VmemLoss([1, 4], 0.5, 1.0, 3),
            (2, 6, 3),
            [[0], [2]],
            id="vmem",
        ),
        pytest.param(
            SpikeLoss([1, 4], 0.5, 0.0, 0.5, 1.0, 3),
            (2, 6, 3),
            [[0], [2]],
            id="spike",
        ),
        pytest.param(
            make_multilabel_loss(False),
            (2, 6, 1),
            [[0, 1, 0], [0, 0, 0]],
            id="multilabel_peak",
        ),
        pytest.param(
            BinaryLatencyControlPeakLoss(2, 1.0, [1, 4]),
            (2, 6, 1),
            [[1], [0]],
            id="latency_peak",
        ),
    ],
)
def test_losses_support_backward(criterion, shape, target):
    """
    Checks that every concrete loss supports backpropagation,
    produces finite nonzero output gradients, and leaves the input output-tensor values unchanged.
    """
    output = (
        torch.linspace(
            0.1,
            0.9,
            steps=shape[0] * shape[1] * shape[2],
        )
        .reshape(shape)
        .requires_grad_()
    )

    target = torch.tensor(target, dtype=torch.long)
    if not isinstance(criterion, MultilabelBinaryPeakLoss):
        target = target.squeeze(1)

    original_output = output.detach().clone()
    loss = compute_loss(criterion, output, target)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    assert output.grad is not None
    assert torch.isfinite(output.grad).all()
    assert torch.count_nonzero(output.grad).item() > 0
    torch.testing.assert_close(output.detach(), original_output)
