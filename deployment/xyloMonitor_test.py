import os
import sys
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from xylo_deployment import XyloExperimentXyloMonitor
import matplotlib.pyplot as plt

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
test_type = 'xyloHdk'
record_power = False
divisive_norm = True
output_mode = "Spike"
new_thrs = [359,180,413,600]

# ------------------------------------------- AUDIO PATHS ------------------------------------------- #
data_config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
partition = "val"
volume_parameter = 0
add_name_tag = f"volume_{abs(volume_parameter)}"
audio_files_path = os.path.join(data_repo_path, f"modified_volume_data/{data_config_id}/{partition}/{add_name_tag}")
config_name = f"config_{data_config_id}_{partition}_volume_{abs(volume_parameter)}.json"
input_path = os.path.join(audio_files_path,config_name)

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
# Model train with backgorund and only high SNR samples
model_path = os.path.join(repo_path,"experiments/trained_checkpoints/afesim3_external/mlruns/521662576074647399/ba641d5f5e714a08b4b801d4b1fa919f/")
trained_model = "checkpoints/epoch=75-acc_macro=1.0000-th=0.70.ckpt"

# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloExperimentXyloMonitor(test_type=test_type, 
                                        model_path=model_path,
                                        checkpoint_name=trained_model,
                                        output_mode=output_mode,
                                        thrs = new_thrs)

xylo_experiment.load_input_data(input_path=input_path)
# xylo_experiment.run(divisive_norm=divisive_norm ,record_power=record_power, verbose=True)

# ------------------------------------------ TEST ANALYSIS ------------------------------------------- #
class_names = ['glass_break', 'gun_shot', 'scream', 'background']
extra_class_names = ['no spikes','multiple outputs']
xylo_experiment.load_results()
xylo_experiment.calculate_metrics(extra_num_classes=2, thr_out=new_thrs)
figure = xylo_experiment.plot_metric_results(class_names=class_names, 
                                             extra_class_names=extra_class_names, 
                                             save_fig=True)

plt.show()
print(xylo_experiment.predictions)


