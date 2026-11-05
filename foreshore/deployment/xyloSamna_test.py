from xylo_deployment import XyloSamnaExperiment
import matplotlib.pyplot as plt

"""
Before using XyloSamna, we recommend you check /docs/tutorial_rare_sound/XyloSim_test.ipynb to understand how
XyloSimExperiment work.
Once you verified your model behavior is as expected with XyloSim, you can now access the SNN core in your board
and test your pre-saved AFESim samples (the same that are needed for XyloSim)

This is a template script that you can modify to test your model.
1. Select the Xylo device you would like to simulate (XyloA2 or XyloA3)
2. Set record_states to True if you want to debug internal states of your network 
and record_power to True if you would like to record power.
3. We recommend to first run the simulation in "Vmem" output_mode, 
since you can later threshold the Vmems and test different thresholds
4. Later you can run again your experiment with output_mode = "Spike" and set the threhsolds that worked best for your model
(Pass the desired thresholds using thr_out)
5. Update the paths of your model and checkpoint name
6. Start the experiment
7. Load the input data
8. Run the experiment
9. Load results
10. Calculate metrics
11. Plot your results

For more information about the specific steps of this experiment See /docs/tutorial_rare_sound/XyloSamna_test.ipynb
In this tutorial you can also run the experiment with a previously trained model.
Note: To use XyloSamna you need to have a Xylo board connected to your computer.
"""

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
device_type = "XyloA3"
record_power = False
record_states = False
output_mode = "Vmem"
# Set new_thrs only when you know why the thrs need to be modified or to explore possible changes on the original thrs
new_thrs = [..., ..., ..., ...]

# ------------------------------------------- MODEL PATHS ------------------------------------------- #
model_path = "path/to/your/trained/model/folder/"
trained_model = "checkpoints/your_best_checkpoint.pt"

# -------------------------------------------- RUN TEST --------------------------------------------- #
xylo_experiment = XyloSamnaExperiment(
    device_type=device_type,
    model_path=model_path,
    checkpoint_name=trained_model,
    output_mode=output_mode,
    thrs=None,
)
xylo_experiment.load_input_data()
xylo_experiment.run(record_states=record_states, record_power=record_power)
xylo_experiment.load_results()

# ----------------------------------------ANALYSIS AND PLOTS ---------------------------------------- #
xylo_experiment.calculate_metrics(thr_out=new_thrs)
class_names = ["classA", "classB", "classC", "classD"]
figure = xylo_experiment.plot_metric_results(class_names=class_names, save_fig=True)

plt.show()
print(xylo_experiment.predictions)
