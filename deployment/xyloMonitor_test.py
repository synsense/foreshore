import os
import sys
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from xylo_deployment import XyloExperimentXyloMonitor
import matplotlib.pyplot as plt

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type='XyloA3'
test_type = 'xyloHdk'
record_power = False
divisive_norm = True
output_mode = "Vmem"
new_thrs = [359,180,413,600]

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
model_path = os.path.join(repo_path,"experiments/trained_checkpoints/729129497103821540/f6130c543f0c474182812fef1feffcee/")
trained_model = "checkpoints/epoch=01-acc_macro=0.4328-th=0.60.pt"
partition = "val"
# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloExperimentXyloMonitor(test_type=test_type,
                                            device_type=device_type,
                                            model_path=model_path,
                                            checkpoint_name=trained_model,
                                            partition=partition,
                                            output_mode=output_mode,
                                            thrs = new_thrs)

# xylo_experiment.load_input_data(input_path=path_test_audios)
xylo_experiment.load_input_data()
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


