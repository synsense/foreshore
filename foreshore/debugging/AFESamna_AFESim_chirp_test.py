import matplotlib.pyplot as plt
from foreshore.debugging.afe_chirp_experiment import AFE_chirp_experiment

"""
In this script we compare the spike activity produced by:

- **AFESim**: the software simulation of the Xylo analog frontend (AFE).
- **AFESamna**: the physical AFE on the connected Xylo development kit.

The experiment plays a chirp through a speaker connected to your PC while AFESamna records the events produced 
from sound captured by the board microphone. The same chirp waveform is also passed directly to AFESim.

This provides a practical check that the board AFE is receiving and encoding audio as expected. 
It also helps compare the simulated AFE with the physical setup used for deployment.

See docs/debugging/AFE_chirp_test.ipynb for more details about this test.
"""
# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type = "XyloA3"
# Specify the duraiton of the chirp signal
duration_input_signal = 2
add_silence = False
exp_tag = "max_volume"

# -------------------------------------------- INITIALIZE TEST --------------------------------------------- #
afe_chirp_exp = AFE_chirp_experiment(
    device_type=device_type,
    duration_input_signal=duration_input_signal,
    add_silence_period=add_silence,
    experiment_tag=exp_tag,
)

# ---------------------------------------- RUN TEST FOR AFE ---------------------------------------- #
# AFESim
afe_chirp_exp.evolve_afe(mode="AFESim")
# AFESamna
afe_chirp_exp.evolve_afe(mode="AFESamna")

# ---------------------------------------- PLOT COMPARISSON ---------------------------------------- #
figure = afe_chirp_exp.plot_comparison(save_fig=True)
plt.show()
