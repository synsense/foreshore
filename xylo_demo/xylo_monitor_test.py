# Instantiate an AFE module, connected to a XyloAudio 3 HDK
import samna
import os
import numpy as np
import json
from xylosim_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from xylo_live import get_wave_object, get_trained_model_config
from xylo_prediction_utils import most_active_prediciton

# ------------------------------------------------------------------ # 
board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #
# SYSTEM PATHS
system = "demolap" #ubuntu or mac or demolap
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
    # model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
    # trained_model = f"{model_path}checkpoints/th=0.90.ckpt"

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
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/3c91b224580349f19b2eea18965a2d6c/"
    # trained_model = "checkpoints/epoch=356-acc_macro=0.9718-th=0.90.ckpt"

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

elif system == "demolap":
    repo_path = "/home/synsense/git/karlita-experimets/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # Model retrain for 13 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/c9056b181d694a44aaee8cb5c254fb47/"
    # trained_model = f"{model_path}checkpoints/th=0.70.ckpt"

    # Model retrain for 13 ch witht 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
    # trained_model = f"{model_path}checkpoints/th=0.90.ckpt"

    # AUDIO PATHS
    # data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}")
    # data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/config_{data_config_id}_{partition}.json")

    # with open(data_folder) as f:
    #     partition_data = json.load(f)

# ================================================================================================================================ #
# SAVE PATHS
save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
unique_exp_name = model_path.split('/')[-2]       
save_results_path = os.path.join(save_results_path,unique_exp_name)
if not os.path.exists(save_results_path):
    os.mkdir(save_results_path)

folder_tag = "dist_10_cm_vol6_pc80percent"
zeros_added = False

results_folder = os.path.join(save_results_path,folder_tag)
if not os.path.exists(results_folder):
    os.mkdir(results_folder)

# Xylo Monitor arguments
divisive_norm = True
record_power = False
output_mode = "Vmem" #Vmem or Spike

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
set_thrs = [10000,10000,10000]
spec['threshold_out'] = set_thrs
xylo_config, is_valid, msg = config_from_specification(**spec)
xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
short_dataset_path = os.path.join(repo_path, f"original_wav_files/{data_config_id}/val_short_dataset")
current_exp_data_path = os.path.join(short_dataset_path, f"original_high_snr/")
data_folder = os.path.join(current_exp_data_path, F"config_{data_config_id}_{partition}.json")
add_name_tag = "high_snr"

with open(data_folder) as f:
    partition_data = json.load(f)

N_samples = len(partition_data)
predictions = np.ones(N_samples) * -1
spike_activity = np.ones((N_samples,3)) * -1

for i, data in enumerate(partition_data):
    if i >1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        if add_name_tag:
            spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
        else:
            spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            if add_name_tag:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added_{add_name_tag}"
            else:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            if add_name_tag:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            else:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)

# ------------------------------------------------------------------------------------------------------------------------ #
volume_parameters = [0,-10,-20]
# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
short_dataset_path = os.path.join(repo_path, f"original_wav_files/{data_config_id}/val_short_dataset")
for vol_param in volume_parameters:
    current_exp_data_path = os.path.join(short_dataset_path, f"volume_{abs(vol_param)}")
    data_folder = os.path.join(current_exp_data_path, F"config_{data_config_id}_{partition}.json")
    add_name_tag = f"vol{abs(vol_param)}"

    with open(data_folder) as f:
        partition_data = json.load(f)

    N_samples = len(partition_data)
    predictions = np.ones(N_samples) * -1
    spike_activity = np.ones((N_samples,3)) * -1

    for i, data in enumerate(partition_data):
        if i> 1:
            break
        test_file = data['path']
        if system == "demolap" or system == "mac":
            new_data_path = data['path'].split('rare-sound-detection/')[-1]
            new_data_path = os.path.join(repo_path,new_data_path)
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
        if i == 0 :
            vmem_activity = np.zeros((N_samples,330,3))
        
        # Perform model predicitons
        if output_mode == "Spike":
            spike_sum_per_neuron = np.sum(model_output, axis=0)
            spike_activity[i,:] = np.sum(model_output, axis=0)
            predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
            print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
        
        elif output_mode == "Vmem":
            vmem_activity[i,:,:] = model_output[:330,:]
            print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
                
        del xylo_monitor

        # Save results
        if output_mode == "Spike":
            if add_name_tag:
                spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
                pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            else:
                spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
                pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            np.save(os.path.join(results_folder, spikes_filename), spike_activity)
            np.save(os.path.join(results_folder, pred_filename), predictions)
        elif output_mode == "Vmem":
            if zeros_added:
                if add_name_tag:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added_{add_name_tag}"
                else:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
            else:
                if add_name_tag:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
                else:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            np.save(os.path.join(results_folder, vmem_filename), vmem_activity)
# ================================================================================================================================ #
# Go back to do all samples for new distance
# ================================================================================================================================ #
# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/config_{data_config_id}_{partition}.json")

with open(data_folder) as f:
    partition_data = json.load(f)

del add_name_tag
N_samples = len(partition_data)
predictions = np.ones(N_samples) * -1
spike_activity = np.ones((N_samples,3)) * -1

for i, data in enumerate(partition_data):
    if i> 1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)

# ================================================================================================================================ #
# Now we go for Spikes
# ================================================================================================================================ #
del output_mode, xylo_config
output_mode = "Spike" #Vmem or Spike

# Load model
xylo_config, set_thrs = get_trained_model_config(model=model,thr_out=None, return_th = True)
xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

for i, data in enumerate(partition_data):
    if i > 1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)
# ================================================================================================================================ #



# ================================================================================================================================ #
# NEW MODEL
# ================================================================================================================================ #



# ================================================================================================================================ #
del model, trained_model, xylo_config, output_mode

model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
trained_model = f"{model_path}checkpoints/th=0.90.ckpt"
# SAVE PATHS
save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
unique_exp_name = model_path.split('/')[-2]       
save_results_path = os.path.join(save_results_path,unique_exp_name)
if not os.path.exists(save_results_path):
    os.mkdir(save_results_path)

folder_tag = "dist_10_cm_vol6_pc80percent"
zeros_added = True

results_folder = os.path.join(save_results_path,folder_tag)
if not os.path.exists(results_folder):
    os.mkdir(results_folder)

# Xylo Monitor arguments
divisive_norm = True
record_power = False
output_mode = "Vmem" #Vmem or Spike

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
set_thrs = [10000,10000,10000]
spec['threshold_out'] = set_thrs
xylo_config, is_valid, msg = config_from_specification(**spec)
xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
short_dataset_path = os.path.join(repo_path, f"original_wav_files/{data_config_id}/val_short_dataset")
current_exp_data_path = os.path.join(short_dataset_path, f"original_high_snr/")
data_folder = os.path.join(current_exp_data_path, F"config_{data_config_id}_{partition}.json")
add_name_tag = "high_snr"

with open(data_folder) as f:
    partition_data = json.load(f)

N_samples = len(partition_data)
predictions = np.ones(N_samples) * -1
spike_activity = np.ones((N_samples,3)) * -1

for i, data in enumerate(partition_data):
    if i>1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        if add_name_tag:
            spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
        else:
            spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            if add_name_tag:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added_{add_name_tag}"
            else:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            if add_name_tag:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            else:
                vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)

# ------------------------------------------------------------------------------------------------------------------------ #
volume_parameters = [0,-10,-20]
# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
short_dataset_path = os.path.join(repo_path, f"original_wav_files/{data_config_id}/val_short_dataset")
for vol_param in volume_parameters:
    current_exp_data_path = os.path.join(short_dataset_path, f"volume_{abs(vol_param)}")
    data_folder = os.path.join(current_exp_data_path, F"config_{data_config_id}_{partition}.json")
    add_name_tag = f"vol{abs(vol_param)}"

    with open(data_folder) as f:
        partition_data = json.load(f)

    N_samples = len(partition_data)
    predictions = np.ones(N_samples) * -1
    spike_activity = np.ones((N_samples,3)) * -1

    for i, data in enumerate(partition_data):
        if i>1:
            break
        test_file = data['path']
        if system == "demolap" or system == "mac":
            new_data_path = data['path'].split('rare-sound-detection/')[-1]
            new_data_path = os.path.join(repo_path,new_data_path)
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
        if i == 0 :
            vmem_activity = np.zeros((N_samples,330,3))
        
        # Perform model predicitons
        if output_mode == "Spike":
            spike_sum_per_neuron = np.sum(model_output, axis=0)
            spike_activity[i,:] = np.sum(model_output, axis=0)
            predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
            print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
        
        elif output_mode == "Vmem":
            vmem_activity[i,:,:] = model_output[:330,:]
            print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
                
        del xylo_monitor

        # Save results
        if output_mode == "Spike":
            if add_name_tag:
                spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
                pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
            else:
                spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
                pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            np.save(os.path.join(results_folder, spikes_filename), spike_activity)
            np.save(os.path.join(results_folder, pred_filename), predictions)
        elif output_mode == "Vmem":
            if zeros_added:
                if add_name_tag:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added_{add_name_tag}"
                else:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
            else:
                if add_name_tag:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_{add_name_tag}"
                else:
                    vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
            np.save(os.path.join(results_folder, vmem_filename), vmem_activity)
# ================================================================================================================================ #
# Go back to do all samples for new distance
# ================================================================================================================================ #
# ------------------------------------------------------------------------------------------------------------------------ #
# REWRITE AUDIO PATHS
data_folder = os.path.join(repo_path, f"original_wav_files/{data_config_id}/{partition}/config_{data_config_id}_{partition}.json")

with open(data_folder) as f:
    partition_data = json.load(f)

del add_name_tag
N_samples = len(partition_data)
predictions = np.ones(N_samples) * -1
spike_activity = np.ones((N_samples,3)) * -1

for i, data in enumerate(partition_data):
    if i>1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)

# ================================================================================================================================ #
# Now we go for Spikes
# ================================================================================================================================ #
del output_mode, xylo_config
output_mode = "Spike" #Vmem or Spike

# Load model
xylo_config, set_thrs = get_trained_model_config(model=model,thr_out=None, return_th = True)
xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

for i, data in enumerate(partition_data):
    if i> 1:
        break
    test_file = data['path']
    if system == "demolap" or system == "mac":
        new_data_path = data['path'].split('rare-sound-detection/')[-1]
        new_data_path = os.path.join(repo_path,new_data_path)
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
    if i == 0 :
        vmem_activity = np.zeros((N_samples,330,3))
    
    # Perform model predicitons
    if output_mode == "Spike":
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        spike_activity[i,:] = np.sum(model_output, axis=0)
        predictions[i] = most_active_prediciton(spike_sum_per_neuron, extra_classes = 2)
        print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
    
    elif output_mode == "Vmem":
        vmem_activity[i,:,:] = model_output[:330,:]
        print(f"Sample:{i}, label {num_label}:{sound_label}, max output per neuron:{np.max(model_output, axis = 0)}")
            
    del xylo_monitor

    # Save results
    if output_mode == "Spike":
        spikes_filename = f"xyloMonitor_spikes_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        pred_filename  = f"xyloMonitor_predictions_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, spikes_filename), spike_activity)
        np.save(os.path.join(results_folder, pred_filename), predictions)
    elif output_mode == "Vmem":
        if zeros_added:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}_zeros_added"
        else:
            vmem_filename = f"xyloMonitor_vmem_{set_thrs[0]}_{set_thrs[1]}_{set_thrs[2]}"
        np.save(os.path.join(results_folder, vmem_filename), vmem_activity)
