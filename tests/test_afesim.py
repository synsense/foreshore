import pytest
import numpy as np


def test_afesim_transform():
    """
    with a synthetic data tests afesim output shape and max_spike_per raster_period

    """
    from foreshore.train.transforms.to_spike_transform import AfeSim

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


def test_afesim3_transform():
    """
    with a synthetic data tests afesim output shape and max_spike_per raster_period

    """
    from foreshore.train.transforms.to_spike_transform import AFESim3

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
        spike_gen_mode="divisive_norm",
        dn_EPS=dn_EPS,
        rate_scale_factor=rate_scale_factor,
        low_pass_averaging_window=low_pass_averaging_window,
        dt=dt,
    )
    spikes = afesim(data)
    assert spikes.shape[0] == n_channels
    assert spikes.shape[1] == pytest.approx(sl / raster_period, rel=0.01)
    assert spikes.max() <= max_spike
    assert spikes.sum() > 0
