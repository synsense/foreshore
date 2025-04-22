import os
import numpy as np
from xylosim_utils import load_ckpt_into_backbone
from rockpool.devices.xylo.syns65302 import  mapper
from rockpool.transform import quantize_methods as q

# ------------------------------------------------------------------------------------------------------------------------ #
# SYSTEM PATHS
system = "ubuntu" #ubuntu or mac or demo
partition = 'val'
data_config_id = "8fa3e5fb1f07ac5db0fc38c1ecf9b4d1ad926d7c" #"28616bf33829798b84af3d20f3a8d2837e30c6ea"

# ------------------------------------------------------------------------------------------------------------------------ #
if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
    # trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

    # Model retrain for 13 ch witht 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
    # trained_model = f"{model_path}checkpoints/th=0.90.ckpt"

elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

    # MODEL PATHS
    # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
    # trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

    # Model retrain for 13 ch with 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/3c91b224580349f19b2eea18965a2d6c/"
    # trained_model = "checkpoints/epoch=356-acc_macro=0.9718-th=0.90.ckpt"
    
    # Model retrain adding background class, with divisive normalization but eliminating the transients at the begining of the sample
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/9cccd8e353df48d9993a481cb41ebdc7/"
    trained_model = "checkpoints/epoch=260-acc_macro=0.9534-th=0.70.ckpt"

# ------------------------------------------------------------------------------------------------------------------------ #
# RESULTS PATHS
save_results_path = os.path.join(repo_path, "experiments/validated_results/xyloHdk")
unique_exp_name = model_path.split('/')[-2]       
save_results_path = os.path.join(save_results_path,unique_exp_name)
zeros_added = False
folder_tag = "dist_15_cm_vol6_pc90percent"
add_name_tag = "original" #"high_snr"
results_folder = os.path.join(save_results_path,folder_tag)

# ------------------------------------------------------------------------------------------------------------------------ #
# SAVING PATHS
results_save_path = f"{repo_path}experiments/validated_results/xyloHdk"
# We use the same folder name as the checkpoint to identify the results of this test
unique_folder_name = model_path.split('/')[-2]
results_save_path = os.path.join(results_save_path,unique_folder_name)
results_save_path = os.path.join(results_save_path,folder_tag)
if zeros_added:
    results_save_path = os.path.join(results_save_path,"ROC_results_independent_zeros_added/")
else:
    results_save_path = os.path.join(results_save_path,"ROC_results_independent/")
if not os.path.exists(results_save_path):
    os.mkdir(results_save_path)

# ------------------------------------------------------------------------------------------------------------------------ #
# LOAD LABELS
input_data_folder = os.path.join(model_path, f"{partition}_data/")
input_filename = os.path.join(input_data_folder,"val_input_data.npy")
data = np.load(input_filename, allow_pickle=True).item()
samples = data['data']
labels = data['label']
N_samples = np.shape(samples)[0]
# ------------------------------------------------------------------------------------------------------------------------ #
# LOAD MODEL TO READ ORIGINAL THREHSOLDS
model, dt = load_ckpt_into_backbone(path_to_ckpt = model_path,ckpt = trained_model,reset_json=False)
# Get specs and xylo configuration
spec = mapper(model.as_graph(), weight_dtype='float', threshold_dtype='float', dash_dtype='float')
spec.update(q.channel_quantize(**spec))
thr_out = spec['threshold_out']
# range_thr = 500
# step_thr = 50
# ------------------------------------------------------------------------------------------------------------------------ #
# DEFINE THE THRESHOLD SWEEP RANGES
# thrs_glass = np.arange(thr_out[0]-range_thr,thr_out[0]+range_thr,step_thr)
# thrs_gun = np.arange(thr_out[1]-range_thr,thr_out[1]+range_thr,step_thr)
# thrs_scream = np.arange(thr_out[2]-range_thr,thr_out[2]+range_thr,step_thr)

# Model 3c9 without zeros added and distance 10cm volume 3 and pc volume at 95%
# thrs_glass = np.arange(60,1000,20)
# thrs_gun = np.arange(60,1000,20)
# thrs_scream = np.arange(60,1000,20)

# Model 3c9 with zeros added and distance 10cm volume 3 and pc volume at 95%
# thrs_glass = np.arange(40,1000,20)
# thrs_gun = np.arange(40,1000,20)
# thrs_scream = np.arange(40,1000,20)

# Model 8f6 distance 10cm volume 3 and pc volume at 95%
# thrs_glass = np.arange(50,1020,20)
# thrs_gun = np.arange(60,550,10)
# thrs_scream = np.arange(50,1020,20)

# Model 8f6 distance 30cm volume 7 and pc volume at 95%
# thrs_glass = np.arange(130,1100,20)
# thrs_gun = np.arange(20,750,15)
# thrs_scream = np.arange(50,1020,20)

# Model 8f6 distance 15cm volume 7 and pc volume at 90%
# thrs_glass = np.arange(130,1100,20)
# thrs_gun = np.arange(20,750,15)
# thrs_scream = np.arange(50,1020,20)

# Model 3c9 with zeros added distance 15cm volume 6 and pc volume at 90%
# thrs_glass = np.arange(250,790,10)
# thrs_gun = np.concatenate((np.arange(40,800,20),np.arange(800,1200,25)))
# thrs_scream = np.concatenate((np.arange(40,800,20),np.arange(800,1200,25)))

# Model 9ccc distance 15cm volume 6 pc volume at 90% 
thrs_glass = np.arange(500,1200,20)
thrs_gun = np.arange(30,900,25)
thrs_scream = np.arange(500,1200,20)
thrs_bck = np.arange(25,1000,28)

# ------------------------------------------------------------------------------------------------------------------------ #
# LOAD THE VMEM RESULTS
base_name = "xyloMonitor_vmem_10000_10000_10000_10000"
base_name+=f"_{add_name_tag}"  
if zeros_added:
    base_name+="zeros_added"
vmem_data_filename = base_name + ".npy"
vmem_activity = np.load(os.path.join(results_folder,vmem_data_filename))

num_classes = 4
for th_gl in thrs_glass:
    print(f'Sweeping glass, with thrs: {th_gl}, 10000, 10000, 10000')
    th_gu, th_s, th_bck = 10000,10000, 10000
    results_name_file = f"xylomonitor_spikes_{th_gl}_{th_gu}_{th_s}_{th_bck}"
    spike_activity = np.zeros((N_samples,num_classes))
    model_output = np.zeros((vmem_activity.shape[1],num_classes))
    for i in range(N_samples):
        signal_gl = vmem_activity[i,:,0]
        signal_gu = vmem_activity[i,:,1]
        signal_s = vmem_activity[i,:,2]
        signal_bck = vmem_activity[i,:,3]

        model_output[:,0] = (signal_gl >= th_gl) * 1.0
        model_output[:,1] = (signal_gu >= th_gu) * 1.0
        model_output[:,2] = (signal_s >= th_s) * 1.0
        model_output[:,3] = (signal_bck >= th_bck) * 1.0

        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)
        
    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)


for th_gu in thrs_gun:
    print(f'Sweeping gun, with thrs: 10000, {th_gu}, 10000, 10000')
    th_gl, th_s, th_bck = 10000,10000,10000
    results_name_file = f"xylomonitor_spikes_{th_gl}_{th_gu}_{th_s}_{th_bck}"
    spike_activity = np.zeros((N_samples,num_classes))
    model_output = np.zeros((vmem_activity.shape[1],num_classes))
    for i in range(N_samples):
        signal_gl = vmem_activity[i,:,0]
        signal_gu = vmem_activity[i,:,1]
        signal_s = vmem_activity[i,:,2]
        signal_bck = vmem_activity[i,:,3]

        model_output[:,0] = (signal_gl >= th_gl) * 1.0
        model_output[:,1] = (signal_gu >= th_gu) * 1.0
        model_output[:,2] = (signal_s >= th_s) * 1.0
        model_output[:,3] = (signal_bck >= th_bck) * 1.0

        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)
        
    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)

for th_s in thrs_scream:
    print(f'Sweeping gun, with thrs: 10000, 10000, {th_s}, 10000')
    th_gl, th_gu, th_bck = 10000,10000, 10000
    results_name_file = f"xylomonitor_spikes_{th_gl}_{th_gu}_{th_s}_{th_bck}"
    spike_activity = np.zeros((N_samples,num_classes))
    model_output = np.zeros((vmem_activity.shape[1],num_classes))
    for i in range(N_samples):
        signal_gl = vmem_activity[i,:,0]
        signal_gu = vmem_activity[i,:,1]
        signal_s = vmem_activity[i,:,2]
        signal_bck = vmem_activity[i,:,3]

        model_output[:,0] = (signal_gl >= th_gl) * 1.0
        model_output[:,1] = (signal_gu >= th_gu) * 1.0
        model_output[:,2] = (signal_s >= th_s) * 1.0
        model_output[:,3] = (signal_bck >= th_bck) * 1.0

        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)
        
    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)

for th_bck in thrs_bck:
    print(f'Sweeping background, with thrs: 10000, 10000, 10000, {th_bck}')
    th_gl, th_gu, th_s = 10000, 10000,10000
    results_name_file = f"xylomonitor_spikes_{th_gl}_{th_gu}_{th_s}_{th_bck}"
    spike_activity = np.zeros((N_samples,num_classes))
    model_output = np.zeros((vmem_activity.shape[1],num_classes))
    for i in range(N_samples):
        signal_gl = vmem_activity[i,:,0]
        signal_gu = vmem_activity[i,:,1]
        signal_s = vmem_activity[i,:,2]
        signal_bck = vmem_activity[i,:,3]

        model_output[:,0] = (signal_gl >= th_gl) * 1.0
        model_output[:,1] = (signal_gu >= th_gu) * 1.0
        model_output[:,2] = (signal_s >= th_s) * 1.0
        model_output[:,3] = (signal_bck >= th_bck) * 1.0

        # Register predicitons, number of spikes, and latency
        spike_activity[i,:] = np.sum(model_output, axis=0)
        
    # Save results
    np.save(os.path.join(results_save_path, results_name_file), spike_activity)
