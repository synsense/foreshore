import numpy as np
import os 
from rare_sound_xylohdk_test import basic_deployment

# Set your paths
# MODEL PATHS
repo_path = "/Users/karla/Repositories/rare-sound-detection"
model_path = os.path.join(repo_path, "experiments/8f654c3751c549fc81d900840ed11829/")
trained_model = f"{model_path}checkpoints/th=1.00.ckpt"
save_results_path = f"{repo_path}/xylohdk_test_results/8f654c3751c549fc81d900840ed11829/"

# AUDIO PATHS
partition = 'val'
data_folder = os.path.join(repo_path, "array_data/")
partition_folder = os.path.join(data_folder, f"{partition}_data")
audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
audio_array_data = os.path.join(audio_data_folder, "array_data.npy")

# Read treshold from terminal arguments
# option = int(sys.argv[1])
option = 0

if option == 0:
    thr_out = [742,93,152]

elif option == 1:
    thr_out = [806,62,91]

else:
    print('Not valid option')
    thr_out = np.nan

# SAVE PATHS
save_path = os.path.join(repo_path, "xylohdk_test_results")
unique_folder_name = save_results_path.split('/')[-2]
save_path = os.path.join(save_path, f"{unique_folder_name}/")
# Prepare tag name for saving the results
tag = f"{partition}_no_transient_th={thr_out[0]}_{thr_out[1]}_{thr_out[2]}"

# Initialize the basic deployment test and set ut up with the current threshold
exp = basic_deployment(model_path, trained_model, input_type = 'audio', record_power=False)
exp.xylo_setup(thr_out = thr_out)

print()
print(f"threshold set to {thr_out}")

# Run experiment:
exp.xylo_test(test_path = audio_array_data,save_tag=tag, wav_path=wav_file_folder, save_path = save_path)



