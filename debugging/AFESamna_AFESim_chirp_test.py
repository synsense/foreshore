import sys
from pathlib import Path
import matplotlib.pyplot as plt
repo_path = str(Path(__file__).parent.parent)
sys.path.append(repo_path)
from afe_chirp_experiment import AFE_chirp_experiment

# ------------------------------------------- TEST PARAMS ------------------------------------------- #
# Select which device are you using for delpoyment, XyloA2 or XyloA3
device_type='XyloA3'
# Specify the duraiton of the chirp signal
duration_input_signal = 2
add_silence = False
exp_tag = 'max_volume'

# -------------------------------------------- INITIALIZE TEST --------------------------------------------- #
afe_chirp_exp = AFE_chirp_experiment(device_type=device_type,
                                     duration_input_signal=duration_input_signal,
                                     add_silence_period=add_silence,
                                     experiment_tag=exp_tag)

# ---------------------------------------- RUN TEST FOR AFE ---------------------------------------- #
# AFESim
afe_chirp_exp.evolve_afe(mode='AFESim')
# AFESamna
afe_chirp_exp.evolve_afe(mode='AFESamna')

# ---------------------------------------- PLOT COMPARISSON ---------------------------------------- #
figure = afe_chirp_exp.plot_comparison(save_fig=False)
plt.show()
