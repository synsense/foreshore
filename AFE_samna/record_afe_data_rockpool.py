# Instantiate an AFE module, connected to a XyloAudio 3 HDK
from rockpool.devices.xylo.syns65302 import AFESamna
import samna
import os
from scipy.io import wavfile
import numpy as np
import simpleaudio as sa

board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #
def get_wave_object(test_file): 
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


# ------------------------------------------------------------------ #
def return_afe_output(test_file, divisive_norm):
    dt_s = 0.01 
    duration, wave_obj = get_wave_object(test_file)
    afe = AFESamna(device=board, config=None, dt = dt_s, divisive_norm=divisive_norm)
    play_obj = wave_obj.play()
    audio_events, _, dict_ = afe.evolve(np.zeros([0, 300, 0]), record=True)
    play_obj.wait_done()

    return audio_events


if __name__ == "__main__":
    import sys
    # MODEL PATHS
    system = "ubuntu" #ubuntu or mac or demo
    partition = 'val'

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection"

        # AUDIO PATHS
        data_folder = os.path.join(repo_path, "array_data/")
        partition_folder = os.path.join(data_folder, f"{partition}_data")
        audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
        wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
        audio_array_data = os.path.join(audio_data_folder, "array_data.npy")

    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

        # AUDIO PATHS
        data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
        data_folder = os.path.join(data_repo_path, "array_data/")
        partition_folder = os.path.join(data_folder, f"{partition}_data")
        audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
        wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
        audio_array_data = os.path.join(audio_data_folder, "array_data.npy")
    

    save_afe_results_path = os.path.join(repo_path,"AFE_samna/AFE_recordings/28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    save_name_folder = os.path.join(save_afe_results_path,"AFE_samna_sdm_15_saturation_fixed/")
    
    # Read treshold from terminal arguments
    # i = int(sys.argv[1])
    i = 1602
    print(" ")
    print(f"Start recording sample {i}")
    test_file = f"{wav_file_folder}sample_{i}.wav"
    name_afe_file = f"afe_sample_{i}"
    auto_spikes = return_afe_output(test_file = test_file, divisive_norm = True)
    auto_spikes = np.asarray(auto_spikes)
    np.save(save_name_folder+name_afe_file, auto_spikes)
    print(f"AFE sample {i} saved")
    
