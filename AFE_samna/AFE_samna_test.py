from chirp_gen import ChirpGen
from audio_test_utils import *
from scipy.io import wavfile
import samna
import numpy as np
import os

# repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
repo_path = "/Users/karla/Repositories/rare-sound-detection/"

# ------------------------------------------- Test parameters ------------------------------------------- #
# Select if you are testing:
# AFESamna: send input audio directly to xylohdk and record the AFE output
# AFESim: simulation of AFE 
test_type = "AFESamna" 

# Selet type of input data for the test
# chirp: input signal is a chirp
# single_frequency: input is an array with a sine of a single frequency
input_signal_type = "single_frequency"

# Other paramters
# sampling frequency of the audio
fs = 48e3
# dt of AFE
dt = 0.009994
# add a silence period when playing audio to AFESamna to give it time to record
add_silence = False
# number of bits used for quantizing the audio signal.
num_bits_Q = 16
input_signal_duration = 5

# ------------------------------------------- Save result paths ------------------------------------------- #
save_afe_results_path = repo_path+"AFE_samna/AFE_recordings/filterbank_test/"

center_freqs=[105,136,201,279,390,542,762,
                1070,1503,2110,2963,4161,5843,
                8204,11582,16611]

# Chirp test specs
# ------------------------ #
fmin = 100
fmax = 8000
period = input_signal_duration

# Single freq. test specs
# ------------------------ #
# List of smd values:
# 19 --> not stable
# 24 --> stable (shift)
# 30 --> stable (shift)
# 23 --> seem stable but needs verification (shift)

main_frequency = 390
sdm = 15
tag = "dn_values_changed_iafth_disable"
# ------------------------------------------- Input data generation ------------------------------------------- #
if input_signal_type == "chirp":
    wav_filename = f"afe_chirp_{fmin}_{fmax}.wav"
    test_folder_in = f"AFE_recordings/28616bf33829798b84af3d20f3a8d2837e30c6ea/chirp_test/input/{wav_filename}"
    test_folder_out = f"AFE_recordings/28616bf33829798b84af3d20f3a8d2837e30c6ea/chirp_test/output/{test_type}/"
    # results_filename = test_type + "_" + input_signal_type + "_" + fmin + "_" + fmax
    results_filename = f"{test_type}_{input_signal_type}_fmin{fmin}_fmax{fmax}"
    # generate the chirp signal
    chirpgen = ChirpGen(
        num_bits_Q=num_bits_Q,
        fmin=fmin,
        fmax=fmax,
        period=period,
        fs=fs
    )
    chirpgen(filename=test_folder_in, duration=input_signal_duration)
    
elif input_signal_type == "single_frequency":
    wav_filename = f"freq_{main_frequency}.wav"
    test_folder_in = "single_freq_test/input/"
    test_folder_out = f"single_freq_test/output/{test_type}/"
    # results_filename = test_type +"_"+input_signal_type+"_freq_"+main_frequency

    filename_q = save_afe_results_path+test_folder_in+wav_filename
    input_sin_signal, _ = generate_single_freq_signal(duration=input_signal_duration,
                                                    fs=fs,
                                                    period=period,
                                                    main_freq=main_frequency,
                                                    num_bits_Q=num_bits_Q)
    if not os.path.exists(filename_q):
        wavfile.write(
                filename=filename_q,
                rate=int(fs),
                data=input_sin_signal,
            )
        
else:
    raise ValueError("Unrecognized input_signal_type, only supporting chirp or single_frequency")

# ------------------------------------------- Run test ------------------------------------------- #
if test_type ==  "AFESamna":
    # Load input data
    # ------------------------ #  
    sample_rate, data = wavfile.read(f"{save_afe_results_path}{test_folder_in}{wav_filename}")
    # sample_rate, data = wavfile.read(repo_path+"/AFE_samna/"+wav_filename)
    record_duration = int(data.shape[0]/sample_rate)

    # Add silence period
    # ------------------------ #
    if add_silence:
        silence_period = np.zeros(sample_rate)
        data = np.concatenate((silence_period.astype(np.int16),data))

    # Get bytes per sample
    # ------------------------ #
    bytes_per_sample = get_bytes_per_sample(data)

    # Find xylo board
    # ------------------------ #
    board = samna.device.open_device("XyloAudio3TestBoard")

    # Test AFESamna
    # ------------------------ #
    # for i in range(10):
    test_folder_out =  f"single_freq_test/output_spk_ratio/"
    results_filename = f"{test_type}_{input_signal_type}_freq_{main_frequency}_board2_sdm{sdm}_{tag}"
    auto_spikes = return_afe_output(data=data,
                                    device=board,
                                    dt_s=dt,
                                    bytes_per_sample=bytes_per_sample,
                                    sample_rate=sample_rate,
                                    divisive_norm=True,
                                    duration=record_duration)
    
    auto_spikes = np.asarray(auto_spikes)
    np.save(save_afe_results_path+test_folder_out+results_filename, auto_spikes)
    print(f"{input_signal_type} test done for AFESamna {tag}")
    # print("Test done for AFESamna freq", main_frequency)

elif test_type == "AFESim":
    from rockpool.devices.xylo.syns65302 import AFESimExternal
    
    spike_gen_mode = "divisive_norm"
    fixed_threshold = None
    dn_EPS = 32
    rate_scale_factor = 63
    low_pass_averaging_window = 84e-3

    # Instantiate AFEsim
    # ------------------------ #
    afesim3 = AFESimExternal.from_specification(spike_gen_mode=spike_gen_mode,
                                                fixed_threshold_vec=fixed_threshold,
                                                dn_EPS=dn_EPS,
                                                rate_scale_factor=rate_scale_factor,
                                                low_pass_averaging_window=low_pass_averaging_window, 
                                                dt=dt)
    
    # Evolve AFEsim
    # ------------------------ #
    afesim_spikes,_,_ = afesim3((input_sin_signal, fs))
    np.save(save_afe_results_path+test_folder_out+results_filename, afesim_spikes)
    print(f"{input_signal_type} test done for AFESim")

else:
    raise ValueError("Unrecognized test type, only supporting AFESamna or AFESim")






