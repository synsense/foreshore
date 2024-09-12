import numpy as np
import os 
import simpleaudio as sa
import sys
from rare_sound_xylohdk_test import basic_deployment

# Set your paths
repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/bfcbbf287e4b4a6c8a9c909b8da17639/"
trained_model = "checkpoints/epoch=497-acc_macro=0.9684-th=0.70.ckpt"
partition = 'val'
partition_folder = f"{partition}_original_data"
audio_array_filename = "rare_sound_3_second_samples.npy"
test_path = f"{repo_path}/{partition_folder}/{audio_array_filename}"
wav_path = repo_path + f"{partition_folder}/wav_files/"

# Read treshold from terminal arguments
thr_out = int(sys.argv[1])

# Prepare tag name for saving the results
tag = f"test_basic_deployment_val_thr_out={str(thr_out)}"

# Initialize the basic deployment test and set ut up with the current threshold
exp = basic_deployment(model_path, trained_model, input_type = 'audio', record_power=False)
exp.xylo_setup(thr_out = thr_out)

print()
print(f"threshold set to {thr_out}")

# Run experiment:
save_path = f"{repo_path}xylohdk_test_results/PR_curve/"
MissRate, FPR = exp.xylo_test(test_path = test_path,save_tag=tag, wav_path=wav_path, save_path = save_path)
print("miss rate and FPR", MissRate, FPR)


