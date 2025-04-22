# Instantiate an AFE module, connected to a XyloAudio 3 HDK
import samna
import os
import numpy as np
import json
from utils.model_validation_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from utils.audio_test_utils import get_wave_object
from rockpool.devices.xylo.syns65302 import config_from_specification, mapper
from rockpool.transform import quantize_methods as q

# ------------------------------------------------------------------ # 
board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #
# SYSTEM PATHS
system = "ubuntu" #ubuntu or mac or demo
partition = 'val'
data_config_id = "28616bf33829798b84af3d20f3a8d2837e30c6ea"

if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    # trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # Model retrain for 13 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/c9056b181d694a44aaee8cb5c254fb47/"
    # trained_model = f"{model_path}checkpoints/th=0.70.ckpt"

    # Model retrain for 13 ch witht 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
    trained_model = f"{model_path}checkpoints/th=0.90.ckpt"

    # AUDIO PATHS
    data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}")
    data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/config_{data_config_id}_{partition}.json")

    with open(data_folder) as f:
        partition_data = json.load(f)

elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
    # trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

    # Model retrain for 13 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/c9056b181d694a44aaee8cb5c254fb47/"
    # trained_model = "checkpoints/epoch=466-acc_macro=0.9650-th=0.70.ckpt"

    # Model retrain for 13 ch with 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/3c91b224580349f19b2eea18965a2d6c/"
    trained_model = "checkpoints/epoch=356-acc_macro=0.9718-th=0.90.ckpt"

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

N_samples = len(partition_data)
# SAVE PATHS
save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
unique_exp_name = model_path.split('/')[-2]       
save_results_path = os.path.join(save_results_path,unique_exp_name)
if not os.path.exists(save_results_path):
    os.mkdir(save_results_path)

folder_tag = "dist_30_cm_vol_5"

results_folder = os.path.join(save_results_path,folder_tag)
if not os.path.exists(results_folder):
    os.mkdir(save_results_path)
# ------------------------------------------------------------------------------------------------------------------------ #
# Xylo Monitor arguments
divisive_norm = True
record_power = False

# When doing threshold sweep, we must set output_mode to 'Spike', otherwise we 
# are running the model over and over again for no reason
output_mode = "Spike"

# Load model
model, model_dt = load_ckpt_into_backbone(model_path, trained_model, reset_json=False)

# ------------------------------------------------------------------------------------------------------------------------ #
# Get specs and xylo configuration
spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.channel_quantize(**spec))
thr_out = spec['threshold_out']
range_dn = 250
range_up = 500 
step_thr = 100

# ------------------------------------------- Threshold sweep ------------------------------------------- #
thrs_glass = np.arange(thr_out[0]-range_dn,thr_out[0]+range_up,step_thr)
thrs_gun = np.arange(thr_out[1]-range_dn,thr_out[1]+range_up,step_thr)
thrs_scream = np.arange(thr_out[2]-range_dn,thr_out[2]+range_up,step_thr)

# ------------------------------------------------------------------------------------------------------------------------ #
for th_gl in thrs_glass:
    print(f'Sweeping glass, with thrs: {th_gl}, 1000, 1000')
    spec['threshold_out'] = [th_gl,1000,1000]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.RealTime
    results_name_file = f"xyloMonitor_spikes_{spec['threshold_out'][0]}_{spec['threshold_out'][1]}_{spec['threshold_out'][2]}"

    spike_activity = np.zeros((N_samples,3))
    for i, data in enumerate(partition_data):
        test_file = data['path']
        sound_label = data['label']
        num_label = data['label_idx']

        duration, wave_obj = get_wave_object(test_file)
        N = int((duration)/model_dt)
        sim_input_data = np.zeros((N,16))
        # Create XyloMonitor object
        xylo_monitor = XyloMonitor(device=board,config=xylo_conf, dt=model_dt,
                                output_mode=output_mode,dn_active=divisive_norm,digital_microphone=True)
        play_obj = wave_obj.play()        
        output, _, rec = xylo_monitor.evolve(input_data = sim_input_data,record=False,record_power=record_power)
        play_obj.wait_done()
        model_output = np.asarray(output)

        # Perform model predicitonss
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)

        del xylo_monitor
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_folder, results_name_file), spike_activity)

# ------------------------------------------------------------------------------------------------------------------------ #
for th_gu in thrs_gun:
    print(f'Sweeping gun, with thrs: 1000, {th_gu}, 1000')
    spec['threshold_out'] = [1000,th_gu,1000]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.RealTime
    results_name_file = f"xyloMonitor_spikes_{spec['threshold_out'][0]}_{spec['threshold_out'][1]}_{spec['threshold_out'][2]}"

    spike_activity = np.zeros((N_samples,3))
    for i, data in enumerate(partition_data):
        test_file = data['path']
        sound_label = data['label']
        num_label = data['label_idx']

        duration, wave_obj = get_wave_object(test_file)
        N = int((duration)/model_dt)
        sim_input_data = np.zeros((N,16))
        # Create XyloMonitor object
        xylo_monitor = XyloMonitor(device=board,config=xylo_conf, dt=model_dt,
                                output_mode=output_mode,dn_active=divisive_norm,digital_microphone=True)
        play_obj = wave_obj.play()        
        output, _, rec = xylo_monitor.evolve(input_data = sim_input_data,record=False,record_power=record_power)
        play_obj.wait_done()
        model_output = np.asarray(output)

        # Perform model predicitonss
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)

        del xylo_monitor
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_folder, results_name_file), spike_activity)

# ------------------------------------------------------------------------------------------------------------------------ #
for th_s in thrs_scream:
    print(f'Sweeping gun, with thrs: 1000, 1000, {th_s}')
    spec['threshold_out'] = [1000,1000,th_s]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.RealTime
    results_name_file = f"xyloMonitor_spikes_{spec['threshold_out'][0]}_{spec['threshold_out'][1]}_{spec['threshold_out'][2]}"

    spike_activity = np.zeros((N_samples,3))
    for i, data in enumerate(partition_data):
        test_file = data['path']
        sound_label = data['label']
        num_label = data['label_idx']

        duration, wave_obj = get_wave_object(test_file)
        N = int((duration)/model_dt)
        sim_input_data = np.zeros((N,16))
        # Create XyloMonitor object
        xylo_monitor = XyloMonitor(device=board,config=xylo_conf, dt=model_dt,
                                output_mode=output_mode,dn_active=divisive_norm,digital_microphone=True)
        play_obj = wave_obj.play()        
        output, _, rec = xylo_monitor.evolve(input_data = sim_input_data,record=False,record_power=record_power)
        play_obj.wait_done()
        model_output = np.asarray(output)

        # Perform model predicitonss
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)

        del xylo_monitor
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_folder, results_name_file), spike_activity)

