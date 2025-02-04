import simpleaudio as sa
import numpy as np
from scipy.io import wavfile
from rockpool.devices.xylo.syns65302 import AFESamna

# -----------  Generate single frequency audio and data ----------- #  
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

# -----------  Calculate bytes per sample ----------- #
def get_bytes_per_sample(data):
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

    return bytes_per_sample


# ------------- Get audio object ------------- #
def get_wave_object(data,bytes_per_sample,sample_rate): 
    wave_obj = sa.WaveObject(
        audio_data= data,
        num_channels=1,
        bytes_per_sample=bytes_per_sample,
        sample_rate=sample_rate
    )

    return wave_obj   

# ------------- Run AFESamna -------------- #
def return_afe_output(data,device,dt_s,bytes_per_sample,sample_rate, divisive_norm,duration):
    wave_obj = get_wave_object(data,bytes_per_sample,sample_rate)
    num_time_steps = int(duration/dt_s)
    afe = AFESamna(device=device, config=None, dt = dt_s, divisive_norm=divisive_norm)    
    play_obj = wave_obj.play()
    audio_events, _, dict_ = afe.evolve(np.zeros([0, num_time_steps, 0]), record=True)
    play_obj.wait_done()
    del afe

    return audio_events

def read_write_buffers(device, filename, num_registers = 371):
    # filename = "register_using_mic_sdm15_dnvalues_changed_iafth_disable.csv"
    from rockpool.devices.xylo.syns65302 import xa3_devkit_utils as hdkutils
    import csv

    read_buffer = hdkutils.new_xylo_read_buffer(device)
    write_buffer = hdkutils.new_xylo_write_buffer(device)
    fieldnames = ['register_number', 'register_value']
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(num_registers):
            if i != 0:
                reg_value = hdkutils.read_register(read_buffer =read_buffer,
                        write_buffer = write_buffer, address = i)
                writer.writerow({'register_number': i , 'register_value': reg_value[0]})