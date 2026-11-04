import os
import sys
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from xylo_deployment import XyloExperimentXyloSim
import matplotlib.pyplot as plt
# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type='XyloA3'
# Select if you are testing:
# xyloSamna: send input spikes directly to xylohdk 
# xyloSim: simulation of xylohdk 
record_power = False
record_states = False
output_mode = "Vmem"
#Choose the thresholds you would like to use for the experiments. 
# If None, the experiemnt will use the default quantized threhsolds
# Set new_thrs only when you know why the thrs need to be modified or to explore possible changes on the original thrs
new_thrs = [...,...,...,...] 

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
model_path = os.path.join(repo_path,"docs/tutorial_rare_sound/experiments/trained_checkpoints/ba641d5f5e714a08b4b801d4b1fa919f/")
trained_model = "checkpoints/th=0.70.pt"

# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloExperimentXyloSim(device_type=device_type,
                                        model_path=model_path,
                                        checkpoint_name=trained_model,
                                        output_mode=output_mode,
                                        thrs = None)
xylo_experiment.load_input_data()
xylo_experiment.run(record_states=record_states,record_power=record_power)
xylo_experiment.load_results()

# ----------------------------------------ANALYSIS AND PLOTS ---------------------------------------- #
xylo_experiment.calculate_metrics(thr_out=new_thrs)
class_names = ['classA', 'classB', 'classC', 'classD']
figure = xylo_experiment.plot_metric_results(class_names=class_names,
                                             save_fig=True)

plt.show()
print(xylo_experiment.predictions)

