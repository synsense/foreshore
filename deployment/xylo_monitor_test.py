# Instantiate an AFE module, connected to a XyloAudio 3 HDK
import samna
import os
import numpy as np
import json
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from utils.model_validation_utils import load_ckpt_into_backbone, get_trained_model_config
from utils.audio_test_utils import get_wave_object
from utils.model_validation_utils import most_active_prediciton

# ------------------------------------------------------------------ # 
board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #
# SYSTEM PATHS
system = "ubuntu" #ubuntu or mac or demolap
partition = 'val'
# data_config_id = "28616bf33829798b84af3d20f3a8d2837e30c6ea"
# data_config_id = "8fa3e5fb1f07ac5db0fc38c1ecf9b4d1ad926d7c"
data_config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"

if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    # trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # Model retrain adding background class, with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/9cccd8e353df48d9993a481cb41ebdc7/"
    # trained_model = f"{model_path}checkpoints/th=0.70.ckpt"

    # Model train with backgorund and only high SNR samples
    # model_path = repo_path + "experiments/trained_checkpoints/mlruns/ba641d5f5e714a08b4b801d4b1fa919f/"
    # trained_model = "checkpoints/th=0.70.ckpt"

    # BASE AUDIO PATH
    data_repo_path = os.path.join(repo_path, f"original_wav_files")

elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
    # trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

    # Model retrain adding background class, with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/9cccd8e353df48d9993a481cb41ebdc7/"
    # trained_model = "checkpoints/epoch=260-acc_macro=0.9534-th=0.70.ckpt"

    # Model train with backgorund and only high SNR samples
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/ba641d5f5e714a08b4b801d4b1fa919f/"
    trained_model = "checkpoints/epoch=75-acc_macro=1.0000-th=0.70.ckpt"

    # BASE AUDIO PATH
    data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"

elif system == "demolap":
    repo_path = "/home/synsense/git/karlita-experimets/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    # trained_model = f"checkpoints/th=1.00.ckpt"

    # Model retrain adding background class, with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/95c3e5eeab79426c89e49f662b102e28/"
    # trained_model = f"checkpoints/th=0.70.ckpt"

    # Model train with backgorund and only high SNR samples
    model_path = repo_path + "experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/"
    trained_model = "checkpoints/th=0.70.ckpt"

    # BASE AUDIO PATH
    data_repo_path = os.path.join(repo_path, f"original_wav_files")

# ============================================================================== #
# AUDIO PATHS
volume_parameter = 0
add_name_tag = f"volume_{abs(volume_parameter)}"

# audio_files_path = os.path.join(data_repo_path, f"{data_config_id}/{partition}/{add_name_tag}")
audio_files_path = os.path.join(data_repo_path, f"modified_volume_data/{data_config_id}/{partition}/{add_name_tag}")
config_name = f"config_{data_config_id}_{partition}_volume_{abs(volume_parameter)}.json"

with open(os.path.join(audio_files_path,config_name)) as f:
        partition_data = json.load(f)

# ============================================================================== #
# SAVE PATHS
save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
unique_exp_name = model_path.split('/')[-2]       
save_results_path = os.path.join(save_results_path,unique_exp_name)
if not os.path.exists(save_results_path):
    os.mkdir(save_results_path)

folder_tag = "dist_15_cm_audiocompu_100_vol_8"
zeros_added = False

results_folder = os.path.join(save_results_path,folder_tag)
if not os.path.exists(results_folder):
    os.mkdir(results_folder)

# ============================================================================== #
# MODEL LOAD ADN CONFIGURATION
# Load model
model, model_dt = load_ckpt_into_backbone(model_path, trained_model, reset_json=False)
# xylo_config, set_thrs = get_trained_model_config(model=model,thr_out=None, return_th = True)
# xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

# IF REWRITING THRS:
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
from rockpool.transform import quantize_methods as q
# Get specs and xylo configuration
spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.channel_quantize(**spec))
set_thrs = [359,180,413,600]
spec['threshold_out'] = set_thrs
xylo_config, is_valid, msg = config_from_specification(**spec)
xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime


# ============================================================================== #
# XYLO MONITOR CONFIGURATION
divisive_norm = True
record_power = True
output_mode = "Spike" #Vmem or Spike
num_classes = 4

N_samples = len(partition_data)
predictions = np.ones(N_samples) * -1
spike_activity = np.ones((N_samples,num_classes)) * -1

for i, data in enumerate(partition_data):
    test_file = data['path']
    # We need to rewrite the paths
    if system == "demolap" or system == "mac":
        audio_name = test_file.split(f"{add_name_tag}/")[-1]
        new_data_path = os.path.join(audio_files_path,audio_name)
        test_file = new_data_path
    sound_label = data['label']
    num_label = data['label_idx']

    duration, wave_obj = get_wave_object(test_file)
    N = int((duration)/model_dt)
    sim_input_data = np.zeros((N,16))
    # Create XyloMonitor object
    xylo_monitor = XyloMonitor(device=board,config=xylo_config, dt=model_dt,
                            output_mode=output_mode,dn_active=divisive_norm,digital_microphone=True)
    play_obj = wave_obj.play()        
    output, _, rec = xylo_monitor.evolve(input_data = sim_input_data,record=False,record_power=record_power)
    play_obj.wait_done()
    model_output = np.asarray(output)
    
    # If output mode is Spikes: perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")

    # If output mode is Vmem: Save the Vmem for all the audio samples
    elif output_mode == "Vmem":
        if i == 0 :
            vmem_activity = np.zeros((N_samples,330,num_classes))
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")

    # Calculate mean power
    if record_power:
        if i == 0 :
            record_dict = {}
            for key in rec.keys():
                record_dict[key] = np.zeros(N_samples)
        for key in rec.keys():
            record_dict[key][i] = np.mean(rec[key])
            if rec[key].shape != (300,):
                print(f"Sample {i}, shape {rec[key].shape}")
            
    del xylo_monitor

    # Save results
    base_name = f"_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{set_thrs[3]}_"
    base_name+=add_name_tag
    if zeros_added:
        base_name+="zeros_added"
    if record_power:
        power_filename = f"xyloMonitor_power_measurements" + base_name
        np.save(os.path.join(results_folder, power_filename), record_dict)
    if output_mode == "Spike":
        spikes_filename = f"xyloMonitor_spikes" + base_name
        pred_filename  = f"xyloMonitor_predictions" + base_name
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        vmem_filename = f"xyloMonitor_vmem" + base_name
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)