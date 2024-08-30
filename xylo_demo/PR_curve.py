import numpy as np
import os 
import simpleaudio as sa
import sys
from rare_sound_xylohdk_test import basic_deployment

model_path = 'checkpoints/'
trained_model = "epoch=155-balanced_acc=0.9552-th=1.20.ckpt"
exp_tag = 'Analog_mic_60cm_'

# Set your paths
repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/0e481d254c7b4799a223b2bc9a3efa06/"
trained_model = "checkpoints/epoch=99-acc_micro=0.9464-th=0.90.ckpt"
partition = 'test'
partition_folder = f"{partition}_original_data"
audio_array_filename = "rare_sound_3_second_samples.npy"
test_path = f"{repo_path}/{partition_folder}/{audio_array_filename}"
# wav_path = repo_path + "test_original_data/temporal_wav_folder/"
wav_path = repo_path + "test_original_data/wav_files/"

# Read treshold from terminal arguments
# thr_out = int(sys.argv[1])
thr_out = 500

# Prepare tag name for saving the results
tag = f"test_basic_deployment_val_thr_out={str(thr_out)}"

# Initialize the basic deployment test and set ut up with the current threshold
exp = basic_deployment(model_path, trained_model, input_type = 'audio', record_power=False)
exp.xylo_setup(thr_out = thr_out)

print()
print("threshold set to {thr_out}")

# Run experiment:
MissRate, FPR = exp.xylo_test(test_path = test_path,save_tag=tag, wav_path=wav_path, save_path = "./xylohdk_test_results/PR_curve/")
print("miss rate and FPR", MissRate, FPR)


