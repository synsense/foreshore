import simpleaudio as sa
import numpy as np
from scipy.io import wavfile

# ------------------------------------  Generate single frequency audio and data ------------------------------------ #  
def generate_single_freq_signal(duration, fs, period, main_freq,num_bits_Q,relative_amplitude=1, save_wav_path = None):

    t_vec = np.arange(0, duration, step=1/fs)
    t_vec_periodic = np.mod(t_vec, period)
    sin_signal = np.sin(main_freq * 2.0*np.pi*t_vec_periodic)

    # quantize the chirp signal
    EPS = 0.0001
    sin_signal = relative_amplitude * sin_signal / (np.max(np.abs(sin_signal)) * (1+EPS))

    if num_bits_Q == 8:
        sin_signal_q = (sin_signal * 2**(num_bits_Q - 1)).astype(np.int8)
    elif num_bits_Q == 16:
        sin_signal_q = (sin_signal * 2**(num_bits_Q - 1)).astype(np.int16)
    else:
        raise ValueError("only 1 or 2 bytes per sample are supported!")
    
    if save_wav_path:
        wavfile.write(
                    filename=save_wav_path,
                    rate=int(fs),
                    data=sin_signal_q,
                )

    return sin_signal_q, t_vec

# ------------------------------------------------  Get audio object ------------------------------------------------ #  
def get_wave_object(test_file, direct_data = None): 
        ''' This function gets an audio file, calculates its bytes per minute
            and returns the wav object to be playerd, together with its duration
            Alternatively, one can give the array and sample rate in case the file
            is not stored as a wavfile. 

            Args:
                test_file (path): path to the .wav object 
                direct_data (Tuple): if not None, the array data and its sampling frequency should be passed as a tupple

            Returns:
                duration: duration of the audio 
                wave_obj: audio object to be played 

        '''
        if direct_data:
             data, sample_rate  = direct_data
        else:
            sample_rate, data = wavfile.read(test_file)

        duration = int(len(data)/sample_rate) # in seconds
        n = data.ndim
        if data.dtype == np.int8:
            bytes_per_sample = 1
        elif data.dtype == np.int16:
            bytes_per_sample = 2
        elif data.dtype == np.int32:
            bytes_per_sample = 4     
        elif data.dtype == np.float32:
            bytes_per_sample = 4   
        else:
            raise ValueError("recorded audio should have 1 or 2 bytes per sample!")

        wave_obj = sa.WaveObject(
            audio_data= data,
            num_channels=data.ndim,
            bytes_per_sample=bytes_per_sample,
            sample_rate=sample_rate
        )  

        return duration,wave_obj   
