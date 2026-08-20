import os
import sys
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from xylo_deployment import XyloExperimentXyloMonitor
import matplotlib.pyplot as plt
from data_preparation.prepare_demo_audios import DemoAudios

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type='XyloA3'
test_type = 'xyloHdk'
record_power = False
divisive_norm = True
output_mode = "Spike"
new_thrs = [359,180,413,600]

# ------------------------------------------- AUDIO PATHS ------------------------------------------- #
partition = "val"
config_id = "e629ae9704ff377e96ffa1e86431c56f06297e9d"
data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
vol = 0

demo_audios = DemoAudios(partition=partition, 
                            config_id=config_id, 
                            data_repo_path=data_repo_path)


# Update the general config with the local data repo path
config_test_audios = demo_audios.update_audio_paths()

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
# Model train with backgorund and only high SNR samples
model_path = os.path.join(repo_path,"experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/")
trained_model = "checkpoints/th=0.70.ckpt"

# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloExperimentXyloMonitor(test_type=test_type,
                                            device_type=device_type,
                                            model_path=model_path,
                                            checkpoint_name=trained_model,
                                            output_mode=output_mode,
                                            thrs = new_thrs)

xylo_experiment.load_input_data(input_path=config_test_audios)
# We now set up XyloMonitor. It is important to not move the board, and avoid making noise during the set-up 
# If using XyloA2, the configuration will last a bit longer, since we need to force a pause of 40 seconds.
# During this time, xylo board is capturing backgorund noise.
xylo_experiment.set_up(divisive_norm=divisive_norm)
xylo_experiment.run(record_power=record_power, verbose=True)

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


