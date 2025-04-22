# Instantiate an AFE module, connected to a XyloAudio 3 HDK
from rockpool.devices.xylo.syns65302 import AFESamna
import samna
import os
import sys
import json
import numpy as np

# ------------------------------------------------------------------ #
board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #

# SYSTEM PATHS
system = "ubuntu" #ubuntu or mac or demo
partition = 'val'
dt_s = 0.01 
divisive_norm = True
# data_config_id = "28616bf33829798b84af3d20f3a8d2837e30c6ea"
data_config_id = "8fa3e5fb1f07ac5db0fc38c1ecf9b4d1ad926d7c"

if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection"
    sys.path.append(repo_path)
    
    # AUDIO PATHS
    data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/config_{data_config_id}_{partition}.json")
    with open(data_folder) as f:
        partition_data = json.load(f)

elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
    sys.path.append(repo_path)

    # AUDIO PATHS
    data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
    if partition == "train" or partition == "val":
        data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_train_val.json")
    elif partition == "test":
        data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_test.json")    
    
    with open(data_json_config) as f:
        config = json.load(f)

    if partition == "train":
        partition_data = config['train']
    elif partition == "val":
        partition_data = config['validation']
    elif partition == "test":
        partition_data = config['test']

from utils.audio_test_utils import get_wave_object
# ------------------------------------------------------------------------------------------------------------------------ #
save_afe_results_path = os.path.join(repo_path,f"AFE_samna/AFE_recordings/{data_config_id}/")
experiment_name = 'distance_15cm_70_82_jabra'
save_name_folder = os.path.join(save_afe_results_path,f"{experiment_name}/")
if not os.path.exists(save_name_folder):
    os.mkdir(save_name_folder)
# ------------------------------------------------------------------------------------------------------------------------ #

add_name_tag = "original_snr_30"
# Change audio paths
base_audio_path = os.path.join(repo_path, f"original_wav_files/{data_config_id}/")
dataset_type_path = os.path.join(base_audio_path, "val_short_dataset/")
final_audio_path = os.path.join(dataset_type_path, f"{add_name_tag}/")
data_folder = os.path.join(final_audio_path, f"config_{data_config_id}_{partition}.json")

with open(data_folder) as f:
    partition_data = json.load(f)

for i, data in enumerate(partition_data):
    test_file = data['path']
    sound_label = data['label']
    num_label = data['label_idx']
    name_afe_file = f"afe_sample_{i}"
    duration, wave_obj = get_wave_object(test_file)
    N = int((duration)/dt_s)
    print(f"Start recording {sound_label} sample {i}")
    afe = AFESamna(device=board, config=None, dt = dt_s, divisive_norm=True)
    play_obj = wave_obj.play()
    audio_events, _, dict_ = afe.evolve(np.zeros([0, N, 0]), record=True)
    play_obj.wait_done()
    audio_events = np.asarray(audio_events)
    np.save(save_name_folder+name_afe_file, audio_events)
    del afe
    print(f'done recording')
    

