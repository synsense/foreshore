import numpy as np
from scipy.io import wavfile
from typing import Union
import os
from pathlib import Path


class ChirpGen:
    def __init__(
        self,
        num_bits_Q: int = 8,
        fmin: float = 100,
        fmax: float = 8000,
        period: float = 1,
        fs: float = 16000,
    ):
        """this is a simple class for producing audio chirp signals.

        Args:
            num_bits_Q(int, optional): number of bits used for quantizing the audio signal. Defaults to 8 bits.
            fmin (float, optional): minimim frequency. Defaults to 100.
            fmax (float, optional): maximum frequency. Defaults to 8000.
            period (float, optional): period of the chirp signal. Defaults to 1.
            fs (float, optional): sampling rate of the audio chirp signal. Defaults to 16000 Hz.
        """
        self.fmin = fmin
        self.fmax = fmax
        self.period = period
        if num_bits_Q not in [8, 16]:
            raise ValueError("only 8 or 16 bits per sample are supported!")
        self.num_bits_Q = num_bits_Q
        self.fs = fs

    def evolve(
        self,
        duration: float = 1,
        relative_amplitude: float = 1.0,
        filename: str = ".chirp.wav",
    ) -> Union[np.ndarray, str]:
        """this function produces a chirp of given duration.

        Args:
            duration (float, optional): duration of the audio signal. Defaults to 1.
            relative_amplitude (float, optional): relative amplitude of the the audio signal compared with the full amplitude. Defaults to 1.0 for full amplitude.
            filename (str, optional): filename used for storing the chirp signal.

        Returns:
            Union[np.ndarray, str]: an array containing the quantzied audio and the name of the audio file.
        """

        t_vec = np.arange(0, duration, step=1 / self.fs)
        t_vec_periodic = np.mod(t_vec, self.period)
        inst_freq = self.fmin + (self.fmax - self.fmin) * t_vec_periodic / self.period

        inst_phase = 2 * np.pi * np.cumsum(inst_freq) * 1 / self.fs
        random_phase = 2 * np.pi * np.random.rand(1)[0]
        chirp_sig = np.sin(inst_phase + random_phase)

        # quantize the chirp signal
        EPS = 0.0001
        chirp_sig = (
            relative_amplitude * chirp_sig / (np.max(np.abs(chirp_sig)) * (1 + EPS))
        )

        if self.num_bits_Q == 8:
            chirp_sig_q = (chirp_sig * 2 ** (self.num_bits_Q - 1)).astype(np.int8)
        elif self.num_bits_Q == 16:
            chirp_sig_q = (chirp_sig * 2 ** (self.num_bits_Q - 1)).astype(np.int16)
        else:
            raise ValueError("only 1 or 2 bytes per sample are supported!")

        wavfile.write(
            filename=filename,
            rate=int(self.fs),
            data=chirp_sig_q,
        )

        return chirp_sig_q, t_vec, filename

    def __call__(self, *args, **kwargs) -> Union[np.ndarray, str]:
        """This is the same as evolve function.

        Returns:
            Union[np.ndarray, str]: output chirp signal and the corresponding audio file.
        """
        return self.evolve(*args, **kwargs)
