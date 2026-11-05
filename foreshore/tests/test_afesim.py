import numpy as np
import pytest


def test_afesim_transform():
    """
    with a synthetic data tests afesim output shape and max_spike_per raster_period

    """
    try:
        from training_testing.transforms.to_spike_transform import AfeSim

        np.random.seed(123)
        sr = 16_000  # sample rate
        raster_period = 0.01
        max_spike = 15
        n_channels = 16
        sl = 1  # sample length
        data = np.random.rand(1, sr * sl)

        afesim = AfeSim(
            sample_length=sl,
            fs=sr,
            raster_period=raster_period,
            max_spike_per_period=max_spike,
        )
        spikes = afesim(data)
        assert spikes.shape == (n_channels, sl / raster_period)
        assert spikes.max() <= max_spike
        assert spikes.sum() > 0
    except ModuleNotFoundError:
        (
            " AFESim emeperical is not included in the latest release of Rockpool, this test needs to be run with the latest develop version "
        )


def test_afesim3_transform():
    """
    with a synthetic data tests afesim output shape and max_spike_per raster_period

    """
    try:
        from training_testing.transforms.to_spike_transform import AFESim3

        np.random.seed(123)
        fs = 16_000
        dn_EPS = 32
        rate_scale_factor = 63
        low_pass_averaging_window = 0.084
        dt = 0.009994
        raster_period = 0.01
        max_spike = 15
        n_channels = 16
        sl = 1  # sample length
        data = np.random.rand(1, fs * sl)

        afesim = AFESim3(
            fs=fs,
            dn_EPS=dn_EPS,
            rate_scale_factor=rate_scale_factor,
            low_pass_averaging_window=low_pass_averaging_window,
            dt=dt,
        )
        spikes = afesim(data)
        assert spikes.shape == (n_channels, fs / raster_period)
        assert spikes.max() <= max_spike
        assert spikes.sum() > 0
    except ModuleNotFoundError:
        (
            " AFESimExternal is not included in the latest release of Rockpool, this test needs to be run with the latest develop version "
        )
