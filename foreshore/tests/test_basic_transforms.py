import numpy as np
import pytest
from foreshore.training_testing.transforms.basic_transforms import (
    RobustAmplitudeScale,
    AmplitudeScale,
    SwapAxes,
    LabelMapping,
)

# -------------------------------- RobustAmplitudeScale -------------------------------- #


def test_robust_scale_excludes_outlier_from_reference():
    """
    Checks that the robust reference excludes the extreme value,
    but the outlier itself is still scaled—not clipped.
    """
    # The largest amplitude is an outlier; the reference amplitude is 2.
    data = np.array([-2.0, 1.0, 2.0, 100.0])

    transform = RobustAmplitudeScale(
        max_robust_amplitude=0.158,
        outlier_percent=0.5,
    )
    result = transform(data)

    expected = np.array([-0.158, 0.079, 0.158, 7.9])

    np.testing.assert_allclose(result, expected)

    # Outliers are scaled, not clipped.
    assert result[-1] > transform.max_robust_amplitude


def test_robust_scale_default_outlier_fraction():
    """
    Checks that the default 1% outlier setting excludes two extreme values among
    200 samples when selecting the reference.
    """
    # Two outliers among 200 samples: the reference should remain 1.
    data = np.concatenate([np.ones(198), [100.0, -100.0]])

    result = RobustAmplitudeScale()(data)

    np.testing.assert_allclose(result[:198], np.full(198, 0.158))
    np.testing.assert_allclose(result[198:], [15.8, -15.8])


def test_robust_scale_silent_input_is_unchanged():
    """
    Confirms that all-zero input is returned unchanged, without producing invalid values.
    """
    data = np.zeros((1, 20))

    result = RobustAmplitudeScale()(data)

    assert result is data
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, data)


def test_robust_scale_zero_outlier_fraction_uses_peak():
    """
    Checks that setting the outlier fraction to zero uses the absolute maximum for scaling.
    """
    data = np.array([-4.0, -2.0, 0.0, 1.0])

    transform = RobustAmplitudeScale(
        max_robust_amplitude=2.0,
        outlier_percent=0.0,
    )

    np.testing.assert_allclose(
        transform(data),
        [-2.0, -1.0, 0.0, 0.5],
    )


def test_robust_scale_zero_reference_falls_back_to_peak():
    """
    Checks that a zero robust reference triggers peak-based scaling instead of division by zero.
    """
    data = np.array([0.0, 0.0, 0.0, -10.0])

    transform = RobustAmplitudeScale(
        max_robust_amplitude=0.158,
        outlier_percent=0.5,
    )

    result = transform(data)

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0, -0.158])


@pytest.mark.parametrize("outlier_percent", [-0.01, 1.0, 1.5])
def test_robust_scale_rejects_invalid_outlier_fraction(outlier_percent):
    """
    Expects ValueError for negative fractions or values greater than or equal to one.
    """
    with pytest.raises(ValueError, match="outlier_percent"):
        RobustAmplitudeScale(outlier_percent=outlier_percent)


def test_robust_scale_empty_input_is_unchanged():
    """
    Confirms that an empty array is returned unchanged.
    """
    data = np.array([], dtype=float)

    result = RobustAmplitudeScale()(data)

    assert result is data


# ------------------------------------ AmplitudeScale ----------------------------------- #


def test_amplitude_scale_uses_absolute_peak():
    """
    Checks that scaling uses the largest absolute amplitude,
    including when the peak is negative.
    """
    data = np.array([-4.0, -2.0, 0.0, 1.0])

    result = AmplitudeScale(max_amplitude=2.0)(data)

    np.testing.assert_allclose(result, [-2.0, -1.0, 0.0, 0.5])


def test_amplitude_scale_default_target():
    """
    Checks that the default target peak is 0.158.
    """
    data = np.array([-2.0, 1.0])

    result = AmplitudeScale()(data)

    np.testing.assert_allclose(result, [-0.158, 0.079])


def test_amplitude_scale_silent_input():
    """
    Confirms that silent input remains zero and produces no invalid values.
    """
    data = np.zeros((1, 20))

    result = AmplitudeScale()(data)

    assert result.shape == data.shape
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, data)


@pytest.mark.parametrize(
    "transform",
    [
        AmplitudeScale(max_amplitude=2.0),
        RobustAmplitudeScale(
            max_robust_amplitude=2.0,
            outlier_percent=0.0,
        ),
    ],
    ids=["amplitude", "robust"],
)
def test_scaling_uses_one_factor_across_channels(transform):
    """
    Checks that both scalers use one shared factor across channels,
    preserve shape, and do not modify the original array.
    """
    data = np.array(
        [
            [-4.0, 2.0],
            [1.0, -2.0],
        ]
    )
    original = data.copy()

    result = transform(data)

    assert result.shape == data.shape
    np.testing.assert_allclose(
        result,
        [[-2.0, 1.0], [0.5, -1.0]],
    )
    np.testing.assert_array_equal(data, original)


# --------------------------------------- SwapAxes -------------------------------------- #


def test_swap_axes_defaults():
    """
    Checks that the default operation swaps axes 0 and 1, including the resulting values and shape.
    """
    data = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
        ]
    )

    result = SwapAxes()(data)

    expected = np.array(
        [
            [1, 4],
            [2, 5],
            [3, 6],
        ]
    )

    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result, expected)


def test_swap_axes_custom_axes():
    """
    Checks that swapping axes 0 and 2 correctly relocates every element in a three-dimensional array.
    """
    data = np.arange(24).reshape(2, 3, 4)

    result = SwapAxes(ax1=0, ax2=2)(data)

    assert result.shape == (4, 3, 2)

    for i in range(2):
        for j in range(3):
            for k in range(4):
                assert result[k, j, i] == data[i, j, k]


def test_swap_axes_twice_restores_input():
    """
    Confirms that applying the same swap twice restores the original array.
    """
    data = np.arange(24).reshape(2, 3, 4)
    transform = SwapAxes(ax1=0, ax2=2)

    np.testing.assert_array_equal(transform(transform(data)), data)


# ------------------------------------- LabelMapping ------------------------------------ #


@pytest.mark.parametrize(
    "original_label, expected_label",
    [(1, 0), (2, 1), (3, 1)],
)
def test_label_mapping_allows_shared_target_labels(original_label, expected_label):
    """
    Checks that multiple original labels can map to the same target
    """
    transform = LabelMapping(
        mapping=[
            [1, 0],
            [2, 1],
            [3, 1],
        ]
    )

    assert transform(original_label) == expected_label


def test_label_mapping_does_not_depend_on_row_order():
    """
    Confirms that lookup uses the original label, not its row position.
    """
    transform = LabelMapping(
        mapping=[
            [3, 20],
            [1, 10],
            [2, 30],
        ]
    )

    assert transform(1) == 10
    assert transform(2) == 30
    assert transform(3) == 20


def test_label_mapping_missing_label_raises():
    """
    Expects ValueError when the input label has no mapping.
    """
    transform = LabelMapping(mapping=[[1, 0], [2, 1]])

    with pytest.raises(ValueError, match="not specified"):
        transform(3)


@pytest.mark.parametrize(
    "mapping",
    [
        [[1, 0], [1, 1]],  # Conflicting destinations.
        [[1, 0], [1, 0]],  # Repeated source, even with identical destination.
    ],
)
def test_label_mapping_rejects_duplicate_original_labels(mapping):
    """
    Rejects repeated original labels, whether their destinations differ or are identical.
    """
    with pytest.raises(ValueError, match="unique"):
        LabelMapping(mapping=mapping)


@pytest.mark.parametrize(
    "mapping",
    [
        [],
        [1, 2],
        [[1], [2]],
        [[1, 0, 2], [2, 1, 3]],
    ],
)
def test_label_mapping_rejects_invalid_mapping_shape(mapping):
    """
    Rejects mappings that are not a two-column table, including an empty list.
    """
    with pytest.raises(ValueError, match="mapping"):
        LabelMapping(mapping=mapping)
