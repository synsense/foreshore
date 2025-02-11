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
if __name__ == "__main__":
    import json

    # SYSTEM PATHS
    system = "ubuntu" #ubuntu or mac or demo
    partition = 'val'
    dt_s = 0.01 
    divisive_norm = True
    data_config_id = "28616bf33829798b84af3d20f3a8d2837e30c6ea"

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection"

        # AUDIO PATHS
        data_folder = os.path.join(repo_path, "array_data/")
        if partition == "train" or partition == "val":
            data_json_config = os.path.join(data_folder, f"config_{data_config_id}_train_val.json")
        elif partition == "test":
            data_json_config = os.path.join(data_folder, f"config_{data_config_id}_test.json")

    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

        # AUDIO PATHS
        data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
        if partition == "train" or partition == "val":
            data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_train_val.json")
        elif partition == "test":
            data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_test.json")    

    save_afe_results_path = os.path.join(repo_path,"AFE_samna/AFE_recordings/28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    save_name_folder = os.path.join(save_afe_results_path,"AFE_samna_sdm_15_saturation_fixed/")
    
    # ------------------------------------------------------------------------------------------------------------------------ #
    with open(data_json_config) as f:
        config = json.load(f)

    if partition == "train":
        partition_data = config['train']
    elif partition == "val":
        partition_data = config['validation']
    elif partition == "test":
        partition_data = config['test']

    all_audio_samples = [16,16,1277,543,1602,1258,11]
    for i, data in enumerate(partition_data):
        test_file = data['path']
        sound_label = data['label']
        num_label = data['label_idx']
        if i in all_audio_samples:
            name_afe_file = f"afe_sample_{i}"
            duration, wave_obj = get_wave_object(test_file)
            N = int((duration)/dt_s)
            print(f"Start recording sample {i}")
            afe = AFESamna(device=board, config=None, dt = dt_s, divisive_norm=False)
            play_obj = wave_obj.play()
            audio_events, _, dict_ = afe.evolve(np.zeros([0, N, 0]), record=True)
            play_obj.wait_done()
            audio_events = np.asarray(audio_events)
            np.save(save_name_folder+name_afe_file, audio_events)
            del afe
        
    
