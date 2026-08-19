import os
import sys
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from xylo_deployment import XyloExperimentXyloSamna
import matplotlib.pyplot as plt

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type='XyloA3'
# Select if you are testing:
# xyloSamna: send input spikes directly to xylohdk 
# xyloSim: simulation of xylohdk 
test_type = 'xyloSamna'
record_power = False
record_states = False
output_mode = "Spike"
new_thrs = [500, 200, 600, 300] #None

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
# Model train with backgorund and only high SNR samples
model_path = os.path.join(repo_path,"experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/")
trained_model = "checkpoints/th=0.70.ckpt"

# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloExperimentXyloSamna(test_type=test_type, 
                                          device_type=device_type,
                                          model_path=model_path,
                                          checkpoint_name=trained_model,
                                          output_mode=output_mode,
                                          thrs = new_thrs)
xylo_experiment.load_input_data()
xylo_experiment.run(record_states=record_states,record_power=record_power)
xylo_experiment.load_results()

# ----------------------------------------ANALYSIS AND PLOTS ---------------------------------------- #
xylo_experiment.calculate_metrics(extra_num_classes=2, thr_out=new_thrs)
class_names = ['glass_break', 'gun_shot', 'scream', 'background']
extra_class_names = ['no spikes','multiple outputs']
figure = xylo_experiment.plot_metric_results(class_names=class_names, 
                                             extra_class_names=extra_class_names, 
                                             save_fig=True)

plt.show()
print(xylo_experiment.predictions)
