import numpy as np
import sys
import os
import samna
# repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
# repo_path = "/Users/karla/Repositories/rare-sound-detection/"
# sys.path.append(repo_path)
from rockpool.devices.xylo.syns65302 import XyloSim, XyloSamna, config_from_specification, mapper
from rockpool.transform import quantize_methods as q
from utils.xylohdk_utils import find_xylo
from utils.model_validation_utils import load_ckpt_into_backbone, load_data_from_checkpoint

# ------------------------------------------- Test parameters ------------------------------------------- #
# Select if you are testing:
# xyloSamna: send input spikes directly to xylohdk 
# xyloSim: simulation of xylohdk 
test_type = 'xyloSim'
record_power = False
record_states = False

system = "mac" #ubuntu or mac or demo
partition = 'val'
# MODEL PATHS
if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection/"

    # Model trained with divisive normalizaiton but not removing transients:
    # model_path = os.path.join(repo_path, "experiments/trained_checkpoints/cf3b1784cc194f9f8a06df10bc9ddab1/")
    # trained_model = "checkpoints/th=0.80.ckpt"

    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # Model retrain with divisive normalization, eliminating the transients at the begining of the sample but using AFESimPDM instead of AFESimExternal
    # model_path = repo_path + "experiments/trained_checkpoints/2396c884dc7f4077bf7c94e7e9c2ec79/"
    # trained_model = "checkpoints/th=0.90.ckpt"

    # AUDIO PATHS
    data_folder = os.path.join(repo_path, "array_data/")
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    data_config_folder = '28616bf33829798b84af3d20f3a8d2837e30c6ea/wav_files/'
    wav_files = os.path.join(partition_folder, data_config_folder)


elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

    # Model trained with divisive normalizaiton but not removing transients:
    # model_path = os.path.join(repo_path,"experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/cf3b1784cc194f9f8a06df10bc9ddab1/")
    # trained_model = "checkpoints/epoch=311-acc_macro=0.9690-th=0.80.ckpt"

    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
    trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

    # Model retrain with divisive normalization, eliminating the transients at the begining of the sample but using AFESimPDM instead of AFESimExternal
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_pdm/mlruns/933646483034628990/2396c884dc7f4077bf7c94e7e9c2ec79/"
    # trained_model = "checkpoints/epoch=249-acc_macro=0.9204-th=0.90.ckpt"

    # AUDIO PATHS
    data_folder = "/opt/hdds/karla6/mivia-audio-events/array_data/"
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    data_config_folder = '28616bf33829798b84af3d20f3a8d2837e30c6ea/wav_files/'
    wav_files = os.path.join(partition_folder, data_config_folder)

# ------------------------------------------- Save result paths ------------------------------------------- #
results_save_path = f"{repo_path}experiments/validated_results/{test_type}"
# We use the same folder name as the checkpoint to identify the results of this test
unique_folder_name = model_path.split('/')[-2]
results_save_path = os.path.join(results_save_path,unique_folder_name)
results_save_path = os.path.join(results_save_path,"ROC_results_independant/")
if not os.path.exists(results_save_path):
    os.mkdir(results_save_path)

# ------------------------------------------- Input data paths ------------------------------------------- #
input_data_folder = os.path.join(model_path, f"{partition}_data/")
if not os.path.exists(input_data_folder):
    os.makedirs(input_data_folder)
input_filename = os.path.join(input_data_folder,"val_input_data.npy")
# The data should be located with the checkpoint
# This way, we make sure we are testing the model with the right data
# Ideally we want a function that can read the dataset parameters and call the data module
# I am currently having problems accessing the transforms from the config file. For the moment, 
# I am calling the data here with 'manual' parameters. Please check that your dataset parameters
# match here to make sure you are calling the correct data

if not os.path.exists(input_filename):
    # ===================================================================================== #
    # NOTE: CHECK THIS PARAMETERS!

    from tonic.audio_transforms import FixLength
    from thunder.audio.transforms.basic_transforms import SwapAxes
    from thunder.audio.transforms.to_spike_transform import AFESim3

    path_to_ckpt = model_path
    sample_length = 3
    sampling_freq = 16000.0
    batch_size_val = 1772

    transform = [
    FixLength(length=int(sampling_freq * sample_length), axis=1),
    AFESim3(fs=sampling_freq, spike_gen_mode='divisive_norm', 
            fixed_threshold=None, dn_EPS=32, rate_scale_factor=63, 
            low_pass_averaging_window=0.084, dt=0.009994),
    SwapAxes(ax1=0, ax2=1),
    ]
    # ===================================================================================== #


    #We need to generete now the dictionary that will contain the data
    data = load_data_from_checkpoint(path_to_ckpt =model_path, partition = partition, 
                                     batch_size = 1772, save_path = input_data_folder, 
                                     transform = transform # Here we are passing the trasfroms manually!
                                     )
else:
    data = np.load(input_filename, allow_pickle=True).item()

samples = data['data']
labels = data['label']

# Load model form checkpoints
model, dt = load_ckpt_into_backbone(path_to_ckpt = model_path,ckpt = trained_model,reset_json=False)

# Get specs and xylo configuration
spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.channel_quantize(**spec))
thr_out = spec['threshold_out']
range_thr = 500
step_thr = 50
# ------------------------------------------- Threshold sweep ------------------------------------------- #
thrs_glass = np.arange(thr_out[0]-range_thr,thr_out[0]+range_thr,step_thr)
thrs_gun = np.arange(thr_out[1]-range_thr,thr_out[1]+range_thr,step_thr)
thrs_scream = np.arange(thr_out[2]-range_thr,thr_out[2]+range_thr,step_thr)
#Left here :Setting xyloSim, with thrs: 145, 319, 108 

for th_gl in thrs_glass:
    print(f'Sweeping glass, with thrs: {th_gl}, 1000, 1000')
    spec['threshold_out'] = [th_gl,1000,1000]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    # Set operation mode to Accelerated time
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.AcceleratedTime

    if test_type == 'xyloSamna':
        # Connect to xylohdk
        xylo_node = find_xylo()
        print(xylo_node)
        # Pass xyloconfig to samna object
        Xmod = XyloSamna(device=xylo_node, config=xylo_conf)
        # Set results name to xylosamna
        results_name_file = f"xylosamna_spikes_{th_gl}_1000_1000"

    elif test_type == 'xyloSim':
        # Pass xyloconfig to samna object
        modSim = XyloSim.from_config(config=xylo_conf, dt=dt)
        # Set results name to xylosim
        results_name_file = f"xylosim_spikes_{th_gl}_1000_1000"

    # Run AFEsim samples
    N_samples = np.shape(samples)[0]
    spike_activity = np.zeros((N_samples,3))
    for i in range(N_samples):
        sample, label  = samples[i,:,:],labels[i]
        if test_type == 'xyloSamna':
            Xmod = Xmod.reset_state()
            out, _, rec = Xmod.evolve(sample.astype(int),record = record_states, record_power = record_power)
        elif test_type == 'xyloSim':
            modSim.reset_state()
            out, _, rec = modSim(sample.astype(int), record = record_states)

        # ------------------------------------------------------------------------ #    
        # Insert the prediction of your model here
        # Multiclass prediciton:

        # sum activity of all the neurons by counting the spikes
        model_output = np.asarray(out)
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        num_classes = spike_sum_per_neuron.shape[0]
        # If no neuron spike, predict an extra class that indicates no neuron spike.
        # Here we define it as +1 from the number of classes. For example, if you have classe
        # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
        # On the other extreme case when there are more than one winner neuron, the predict class 
        # will be +2 from the number of classes. In this example the prediciton will be 4
        extra_classes = 2
        if np.sum(spike_sum_per_neuron) == 0:
            predicted_label = num_classes
            max_spikes = 0
            latency = np.nan
            # print(f"Sample {i}: \nNo neuron respond to this audio, label is assigned to {predicted_label}\n"+ 
            #         f"True label is {labels[i]}")
        else:
            # save the neuron id that spike the most and the number of spikes it emitted
            predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
            # Register the latency
            # set activity of most active neuron to zero so we can register the second most active neuron
            spike_sum_per_neuron[predicted_label] = 0
            max_spikes_2nd = np.max(spike_sum_per_neuron)
            # if second most active neuron is as active as most active neuron pick n_classes+2
            if max_spikes == max_spikes_2nd:
                predicted_label = num_classes + 1 # We predict an extra class, which represents that more than one neuron spike
                # print(f"Sample {i}: \nMore than one neuron spike {max_spikes} times, not reliable output \n"+ 
                #         f"True label is {labels[i]}")
            # else:
            #     print(f"Sample {i}: \nModel predicted label {predicted_label} with {max_spikes} number of spikes \n"+ 
            #             f"True label is {labels[i]}")           
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)

for th_gu in thrs_gun:
    print(f'Sweeping gun, with thrs: 1000, {th_gu}, 1000')
    spec['threshold_out'] = [1000,th_gu,1000]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    # Set operation mode to Accelerated time
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.AcceleratedTime

    if test_type == 'xyloSamna':
        # Connect to xylohdk
        xylo_node = find_xylo()
        print(xylo_node)
        # Pass xyloconfig to samna object
        Xmod = XyloSamna(device=xylo_node, config=xylo_conf)
        # Set results name to xylosamna
        results_name_file = f"xylosamna_spikes_1000_{th_gu}_1000"

    elif test_type == 'xyloSim':
        # Pass xyloconfig to samna object
        modSim = XyloSim.from_config(config=xylo_conf, dt=dt)
        # Set results name to xylosim
        results_name_file = f"xylosim_spikes_1000_{th_gu}_1000"

    # Run AFEsim samples
    N_samples = np.shape(samples)[0]
    spike_activity = np.zeros((N_samples,3))
    for i in range(N_samples):
        sample, label  = samples[i,:,:],labels[i]
        if test_type == 'xyloSamna':
            Xmod = Xmod.reset_state()
            out, _, rec = Xmod.evolve(sample.astype(int),record = record_states, record_power = record_power)
        elif test_type == 'xyloSim':
            modSim.reset_state()
            out, _, rec = modSim(sample.astype(int), record = record_states)

        # ------------------------------------------------------------------------ #    
        # Insert the prediction of your model here
        # Multiclass prediciton:

        # sum activity of all the neurons by counting the spikes
        model_output = np.asarray(out)
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        num_classes = spike_sum_per_neuron.shape[0]
        # If no neuron spike, predict an extra class that indicates no neuron spike.
        # Here we define it as +1 from the number of classes. For example, if you have classe
        # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
        # On the other extreme case when there are more than one winner neuron, the predict class 
        # will be +2 from the number of classes. In this example the prediciton will be 4
        extra_classes = 2
        if np.sum(spike_sum_per_neuron) == 0:
            predicted_label = num_classes
            max_spikes = 0
            latency = np.nan
            # print(f"Sample {i}: \nNo neuron respond to this audio, label is assigned to {predicted_label}\n"+ 
            #         f"True label is {labels[i]}")
        else:
            # save the neuron id that spike the most and the number of spikes it emitted
            predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
            # Register the latency
            # set activity of most active neuron to zero so we can register the second most active neuron
            spike_sum_per_neuron[predicted_label] = 0
            max_spikes_2nd = np.max(spike_sum_per_neuron)
            # if second most active neuron is as active as most active neuron pick n_classes+2
            if max_spikes == max_spikes_2nd:
                predicted_label = num_classes + 1 # We predict an extra class, which represents that more than one neuron spike
                # print(f"Sample {i}: \nMore than one neuron spike {max_spikes} times, not reliable output \n"+ 
                #         f"True label is {labels[i]}")
            # else:
            #     print(f"Sample {i}: \nModel predicted label {predicted_label} with {max_spikes} number of spikes \n"+ 
            #             f"True label is {labels[i]}")           
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)


for th_s in thrs_scream:
    print(f'Sweeping gun, with thrs: 1000, 1000, {th_s}')
    spec['threshold_out'] = [1000,1000,th_s]
    xylo_conf, is_valid, msg = config_from_specification(**spec)
    # Set operation mode to Accelerated time
    xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.AcceleratedTime

    if test_type == 'xyloSamna':
        # Connect to xylohdk
        xylo_node = find_xylo()
        print(xylo_node)
        # Pass xyloconfig to samna object
        Xmod = XyloSamna(device=xylo_node, config=xylo_conf)
        # Set results name to xylosamna
        results_name_file = f"xylosamna_spikes_1000_1000_{th_s}"

    elif test_type == 'xyloSim':
        # Pass xyloconfig to samna object
        modSim = XyloSim.from_config(config=xylo_conf, dt=dt)
        # Set results name to xylosim
        results_name_file = f"xylosim_spikes_1000_1000_{th_s}"

    # Run AFEsim samples
    N_samples = np.shape(samples)[0]
    spike_activity = np.zeros((N_samples,3))
    for i in range(N_samples):
        sample, label  = samples[i,:,:],labels[i]
        if test_type == 'xyloSamna':
            Xmod = Xmod.reset_state()
            out, _, rec = Xmod.evolve(sample.astype(int),record = record_states, record_power = record_power)
        elif test_type == 'xyloSim':
            modSim.reset_state()
            out, _, rec = modSim(sample.astype(int), record = record_states)

        # ------------------------------------------------------------------------ #    
        # Insert the prediction of your model here
        # Multiclass prediciton:

        # sum activity of all the neurons by counting the spikes
        model_output = np.asarray(out)
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        num_classes = spike_sum_per_neuron.shape[0]
        # If no neuron spike, predict an extra class that indicates no neuron spike.
        # Here we define it as +1 from the number of classes. For example, if you have classe
        # 0, 1 ,and 2. When no neuron spike, the prediciton will be 3. 
        # On the other extreme case when there are more than one winner neuron, the predict class 
        # will be +2 from the number of classes. In this example the prediciton will be 4
        extra_classes = 2
        if np.sum(spike_sum_per_neuron) == 0:
            predicted_label = num_classes
            max_spikes = 0
            latency = np.nan
            # print(f"Sample {i}: \nNo neuron respond to this audio, label is assigned to {predicted_label}\n"+ 
            #         f"True label is {labels[i]}")
        else:
            # save the neuron id that spike the most and the number of spikes it emitted
            predicted_label, max_spikes = np.argmax(spike_sum_per_neuron), np.max(spike_sum_per_neuron)
            # Register the latency
            # set activity of most active neuron to zero so we can register the second most active neuron
            spike_sum_per_neuron[predicted_label] = 0
            max_spikes_2nd = np.max(spike_sum_per_neuron)
            # if second most active neuron is as active as most active neuron pick n_classes+2
            if max_spikes == max_spikes_2nd:
                predicted_label = num_classes + 1 # We predict an extra class, which represents that more than one neuron spike
                # print(f"Sample {i}: \nMore than one neuron spike {max_spikes} times, not reliable output \n"+ 
                #         f"True label is {labels[i]}")
            # else:
            #     print(f"Sample {i}: \nModel predicted label {predicted_label} with {max_spikes} number of spikes \n"+ 
            #             f"True label is {labels[i]}")           
        # ------------------------------------------------------------------------ #  
        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)

    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)