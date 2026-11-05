import numpy as np
from typing import Union
from dataclasses import dataclass
from rockpool.timeseries import TSContinuous
from rockpool.devices.xylo.syns65302 import AFESimExternal
from rockpool.devices.xylo.syns61201.afe_sim_empirical import AFESim

__all__ = ["AfeSim", "AFESim3", "AFESimPDM_transform_output"]


@dataclass
class AFESim3:
    """
    Initialize AFEsim using the given parameters and AFEsim from rockpool.
    Use this AFEsim transform if you intend to deploy on XyloA3
    See the documentation in rockpool.devices.xylo.syns65302.AFESim
    for more detailed information of the parameters.

    Paremeters:
        fs (float): sampling frequency of the input data, in Hz
        spike_gen_mode (str): The spike generation mode of the AFE. The optioins are "divisive_norm" and "threshold".
        fixed_threshold (Union[int, None]): Used only when `spike_gen_mode = "threshold"`. Default to None.
        dn_EPS (int): Lower bound on spike generation threshold. Default to 32
        rate_scale_factor (int): target `rate_scale_factor` for the `DivisiveNormalization` module. Default to 63
        low_pass_averaging_window (float): target `low_pass_averaging_window` for the `DivisiveNormalization` module. Default to 0.084
        dt (int): dt of the network, the SNN core. Default to 0.001024.
    Args:
        data (np.ndarray): input single- or multi-channel signal.

    Returns:
        np.ndarray: number of spikes per time step for each filterbank in AFE

    """

    fs: float = 16000
    spike_gen_mode: str = None
    fixed_threshold: Union[int, None] = None
    dn_EPS: int = 32
    rate_scale_factor: int = 63
    low_pass_averaging_window: float = 0.084
    dt: float = 0.001024

    def __post_init__(self) -> None:
        if self.spike_gen_mode == "threshold":
            self.fixed_threshold_vec = [self.fixed_threshold for i in range(16)]
            self.dn_inits = {
                "spike_gen_mode": self.spike_gen_mode,
                "fixed_threshold_vec": self.fixed_threshold,
            }
        else:
            self.fixed_threshold_vec = None
            self.dn_inits = {
                "spike_gen_mode": self.spike_gen_mode,
                "fixed_threshold_vec": self.fixed_threshold,
                "dn_EPS": self.dn_EPS,
                "rate_scale_factor": self.rate_scale_factor,
                "low_pass_averaging_window": self.low_pass_averaging_window,
            }

        self.afesim3 = AFESimExternal.from_specification(**self.dn_inits, dt=self.dt)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        if len(audio.shape) != 2 or audio.shape[0] != 1:
            raise ValueError("Audio should be in the form of (1,T)!")

        out, _, _ = self.afesim3((audio[0], self.fs))

        return out.T


@dataclass
class AfeSim:
    """
    Initialize AFEsim using the given parameters and AFEsim from rockpool.
    Use this AFEsim transform if you intend to deploy on XyloA2

    Paremeters:
        fs (float): sampling frequency of the input data, in Hz
        raster_period (float): period to which the generated spikes are rastered. Default: 0.01
        max_spike_per_period(int): maximum number of spikes to be forwarded to SNN in Xylo in a period
        f_interp (float): freaqunecy by which the input signal is interpolated
        sample_length (float): length of sample in seconds
    Args:
        data (np.ndarray): input single- or multi-channel signal.

    Returns:
        np.ndarray: number of spikes per time step for each filterbank in AFE

    """

    fs: float = 16000
    raster_period: float = 0.01
    max_spike_per_period: int = 15
    f_interp: float = 120_000
    sample_length: int = 1

    def interpolate(self, sig_Ts):
        l = len(sig_Ts.times)
        times = np.linspace(0, l / self.fs, self.sample_length * int(self.f_interp))
        sig_inter = sig_Ts._interpolate(times)

        return sig_inter

    def __call__(self, sig):

        self.params = {
            "add_noise": True,
            "add_offset": True,
            "add_mismatch": True,
            "num_workers": 4,
            "fs": self.f_interp,
            "raster_period": self.raster_period,
            "max_spike_per_raster_period": self.max_spike_per_period,
        }

        # create a afe module
        afe = AFESim(**self.params)
        ts = np.linspace(0, self.sample_length, int(self.fs) * self.sample_length)
        sig_Ts = TSContinuous(times=ts, samples=sig, periodic=True)

        sig_inter = self.interpolate(sig_Ts)
        afe_input = sig_inter.reshape(1, self.sample_length * int(self.f_interp))[0]
        spks, _, _ = afe(afe_input)
        spks = afe.raster(np.array(spks))
        spks = np.swapaxes(spks, 0, 1)

        return spks
