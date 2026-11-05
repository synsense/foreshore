import os
from xylo_deployment import XyloMonitorExperiment
import matplotlib.pyplot as plt

"""
This scripts is a template that you can use to evaluate your trained model in **real-time mode** using `XyloMonitor`.
See first /docs/tutorial_rare_sound/XyloSim_test.ipynb and /docs/tutorial_rare_sound/XyloSamna_test.ipynb to verify
the SNN core is working as expected before testing the whole pipeline using XyloMonitor.

Unlike XyloSim and XyloSamna, XyloMonitor does not receive pre-generated AFESim spikes.
Instead, audio is played through the computer speakers, captured by the Xylo development kit microphone, 
and processed by the board’s audio front end before reaching the Xylo SNN core.

To have a step-by-step use of XyloMonitorExperiment, please check the tutorial:
/docs/tutorial_rare_sound/XyloMonitor_test.ipynb

"""
# ------------------------------------------- TEST PARAMS ------------------------------------------- #
device_type = "XyloA3"
record_power = False
divisive_norm = True
output_mode = "Vmem"
# Set new_thrs only when you know why the thrs need to be modified, for example by running the vmem_analysis_xyloMonitor.ipynb
# or to explore possible changes on the original thrs
new_thrs = [359, 150, 300, 650]

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
model_path = "path/to/your/trained/model/folder/"
trained_model = "checkpoints/your_best_checkpoint.pt"
partition = "val"
# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloMonitorExperiment(
    device_type=device_type,
    model_path=model_path,
    checkpoint_name=trained_model,
    partition=partition,
    output_mode=output_mode,
    thrs=None,
)

xylo_experiment.load_input_data()
# We now set up XyloMonitor. It is important to not move the board, and avoid making noise during the set-up
# If using XyloA2, the configuration will last a bit longer, since we need to force a pause of 40 seconds.
# During this time, xylo board is capturing backgorund noise.
xylo_experiment.set_up(divisive_norm=divisive_norm)
xylo_experiment.run(record_power=record_power, verbose=True)

# ------------------------------------------ TEST ANALYSIS ------------------------------------------- #
class_names = ["classA", "classB", "classC", "classD"]
xylo_experiment.load_results()
xylo_experiment.calculate_metrics(thr_out=new_thrs)
figure = xylo_experiment.plot_metric_results(class_names=class_names, save_fig=False)

plt.show()
print(xylo_experiment.predictions)
