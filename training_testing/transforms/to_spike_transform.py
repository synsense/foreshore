import numpy as np
from rockpool.devices.xylo.syns61201.afe_sim_empirical import AFESim
from rockpool.timeseries import TSContinuous
from dataclasses import dataclass
from typing import List, Union, Dict, Optional, Tuple

__all__ = [
    "AfeSim","AFESim3", "AFESimPDM_transform_output"
]

from rockpool.devices.xylo.syns65302 import AFESimExternal, AFESimPDM

@dataclass
class AFESim3:
    fs: float = 16000
    spike_gen_mode: str = None
    fixed_threshold: Union[int, None] = None
    dn_EPS: int = 32
    rate_scale_factor: int = 63
    low_pass_averaging_window: float = 0.084

    """Sampling rate of the audio samples"""

    dt: float = 0.001024
    """dt of the network, the SNN core"""

    def __post_init__(self) -> None:
        if self.spike_gen_mode == "threshold":
            self.fixed_threshold_vec = [self.fixed_threshold for i in range(16)]
            self.dn_inits = {'spike_gen_mode':self.spike_gen_mode,'fixed_threshold_vec':self.fixed_threshold}    
        else:     
            self.fixed_threshold_vec = None
            self.dn_inits = {'spike_gen_mode':self.spike_gen_mode,'fixed_threshold_vec':self.fixed_threshold, 'dn_EPS': self.dn_EPS, 'rate_scale_factor': self.rate_scale_factor,
            'low_pass_averaging_window':self.low_pass_averaging_window}    

        self.afesim3 = AFESimExternal.from_specification(**self.dn_inits, dt = self.dt)

    def __call__(self,audio: np.ndarray) -> np.ndarray:
        if len(audio.shape) != 2 or audio.shape[0] != 1:
            raise ValueError("Audio should be in the form of (1,T)!")
         
        out,_,_ = self.afesim3((audio[0], self.fs))
        
        return out.T
'''@dataclass
class AFESimPDM_transform:
    pdm_inits: dict
    fs: float = 16000
    """Sampling rate of the audio samples"""

   
    def __post_init__(self) -> None:
        self.afesimPDM = AFESimPDM.from_specification(**self.pdm_inits)
    def __call__(self,audio: np.ndarray) -> np.ndarray:
        if len(audio.shape) != 2 or audio.shape[0] != 1:
            raise ValueError("Audio should be in the form of (1,T)!")
         
        _,_,rec_pdm = self.afesimPDM((audio[0], self.fs), record = True)
        input_pdm = (rec_pdm['0_PDMADC']['0_MicrophonePDM_output'] + 1) / 2

        return input_pdm'''

@dataclass
class AfeSim:
    """Initialize AFEsim using the given parameters and AFEsim from rockpool.
    :param float fs:              Sampling frequency of the input data, in Hz
    :param float raster_period: This is the period to which the generated spikes are rastered. Default: 0.01
    :param int max_spike_per_period: maximum number of spikes to be forwarded to SNN in Xylo in a period
    :param float f_interp: The freaqunecy by which the input signal is interpolated
    :param float sample length: The length of sample in seconds

    :return np.array: Number of spikes per time step for each filterbank in AFE
    """
    fs: float = 16000
    raster_period: float = 0.01
    max_spike_per_period: int = 15
    f_interp:float = 120_000
    sample_length: int = 1


    def interpolate(self, sig_Ts):
        l = len(sig_Ts.times)
        times = np.linspace(0, l / self.fs, self.sample_length*int(self.f_interp))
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
        ts = np.linspace(0, self.sample_length, int(self.fs)*self.sample_length)
        sig_Ts = TSContinuous(times=ts, samples=sig, periodic=True)

        sig_inter = self.interpolate(sig_Ts)
        afe_input = sig_inter.reshape(1, self.sample_length*int(self.f_interp))[0]
        spks, _, _ = afe(afe_input)
        spks = afe.raster(np.array(spks))
        spks = np.swapaxes(spks, 0, 1)

        return spks
    
@dataclass
class AFESimPDM_transform_output:

    spike_gen_mode: str = None
    fixed_threshold: Optional[Union[int, Tuple[int]]] = None
    dn_EPS: Optional[Union[int, Tuple[int]]] = 32
    rate_scale_factor: (Optional[int]) = 63
    low_pass_averaging_window: float = 0.084
    dt: float = 0.01
    fs: float = 16000

    """
    Args:
        spike_gen_mode (str): The spike generation mode of the AFE. There are two ways to generate spikes, "divisive_norm" and "threshold".
        fixed_threshold_vec (Optional[Union[int, Tuple[int]]]): Used only when `spike_gen_mode = "threshold"`.

        dn_EPS (Optional[Union[int, Tuple[int]]]): Used only when `spike_gen_mode = "divisive_norm"`. Lower bound on spike generation threshold.
        Using this parameter we can control the noise level in the sense that if average power in a channel is less than EPS, the spike rate of that channel is somehow diminished during spike generation.

        rate_scale_factor (Optional[int]): Target `rate_scale_factor` for the `DivisiveNormalization` module. Defaults to 63.
        
        low_pass_averaging_window (Optional[float], optional): Target `low_pass_averaging_window` for the `DivisiveNormalization` module. Defaults to 84e-3.
        dt(float): simulation time step, this needs to match to the dt of snn model 
        fs (float): sampling frequency of audio samples
    """
   
    def __post_init__(self) -> None:

        if self.spike_gen_mode == "threshold":
            self.fixed_threshold_vec = [self.fixed_threshold for i in range(16)]
            self.dn_inits = {'spike_gen_mode':self.spike_gen_mode,'fixed_threshold_vec':self.fixed_threshold}    
        else:     
            self.fixed_threshold_vec = None
            self.dn_inits = {'spike_gen_mode':self.spike_gen_mode,'fixed_threshold_vec':self.fixed_threshold, 'dn_EPS': self.dn_EPS, 'rate_scale_factor': self.rate_scale_factor,
            'low_pass_averaging_window':self.low_pass_averaging_window}    


        self.afesimPDM = AFESimPDM.from_specification(**self.dn_inits, dt = self.dt)
    def __call__(self,audio: np.ndarray) -> np.ndarray:
        if len(audio.shape) != 2 or audio.shape[0] != 1:
            raise ValueError("Audio should be in the form of (1,T)!")
        
        # Normalize data
        max_abs_value = np.max(abs(audio[0]))
        normalized_audio = audio[0]/max_abs_value
            
        out,_,_ = self.afesimPDM((normalized_audio, self.fs))
        return out.T   