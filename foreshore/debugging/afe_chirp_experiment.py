
import os
import sys
import numpy as np
from pathlib import Path
from scipy.io import wavfile
import matplotlib.pyplot as plt
repo_path= str(Path(__file__).parent.parent)
debug_path = str(Path(__file__).parent)
sys.path.append(debug_path)
from chirp_gen import ChirpGen
sys.path.append(repo_path)
from utils.xylohdk_utils import find_xylo
from utils.audio_test_utils import get_wave_object

dt_AFE_xyloA3 = 0.009994
dt_AFE_xyloA2 = 0.01
# ----------------------------------------- AFESIM PARAMETERS ----------------------------------------- #
AFESIM_A2_PARAMETERS = {'max_spike_per_raster_period' : 15,
                        'add_noise':True,
                        'add_offset' :True,
                        'add_mismatch' : True,
                        'dt':dt_AFE_xyloA2,
                        }

AFESIM_A3_PARAMETERS = {'spike_gen_mode':'divisive_norm',
                        'dn_EPS': 32,
                        'fixed_threshold_vec':None,
                        'rate_scale_factor' :63,
                        'low_pass_averaging_window' : 84e-3,
                        'dt':dt_AFE_xyloA3,
                        }

# ----------------------------------------- AFESAMNA PARAMETERS ----------------------------------------- #
AFESAMNA_A2_PARAMETERS = {'config' : None,
                        'dt':dt_AFE_xyloA2,
                        'auto_calibrate' :False,
                        'amplify_level' : 'mid',
                        'hibernation_mode': False,
                        }

AFESAMNA_A3_PARAMETERS = {'config' : None,
                        'dt':dt_AFE_xyloA3,
                        'hibernation_mode': False,
                        'divisive_norm': True,
                        }

# ----------------------------------------- CHIRP PARAMETERS ----------------------------------------- #
CHIRP_PARAMETERS = {'fs': 48e3, # sampling frequency of the audio in Hz
                    'fmin': 100, # min frequency of the chirp signal in Hz
                    'fmax': 17_000, # max frequency of the chirp signal in Hz
                    'num_bits_Q': 16 # number of bits used for quantizing the audio signal.
                    }

# ------------------------------------------------------------------------------------------- #

class AFE_chirp_experiment():
    """
    AFE_chirp_experiment sets and runs a test for AFESamna and AFESim to compare the behavior of the 
    Analog font-end of xylo board. This experiment requires a XyloAudio board connected to your machine.

    """
    def __init__(self, device_type, duration_input_signal=2, add_silence_period=False,experiment_tag=None):
        """
        Instantiates AFE_chirp_experiment
        Args:
            device_type (str): indicates which device the user wants to use for deployment (XyloA2 or XyloA3)
            duration_input_signal (float): duration of the experiment's input signal in seconds
            add_silence_period (bool): if True, a silence period of the same duration of the signal will be added at the beginning. Default to False
            experiment_tag (str): extra tag name to add to the experiment results filename to identify a specific experiment. For example, let's say the user
            would like to run two experiments with the same parameters but changing the distance between speaker and xylo board. Then the user can add
            a "_distance_5cm" and "_distance_10cm" to the results filename and compare them later. Default to None

        """

        self.device_type = device_type
        self.duration_input_signal=duration_input_signal
        self.fs=CHIRP_PARAMETERS['fs']
        self.fmin=CHIRP_PARAMETERS['fmin']
        self.fmax=CHIRP_PARAMETERS['fmax']
        self.num_bits_Q=CHIRP_PARAMETERS['num_bits_Q']

        self.prepare_folders()
        self.generate_chirp_file_name_tag(experiment_tag=experiment_tag)
        # Load or generate chirp data
        self.load_data(add_silence_period=add_silence_period)
        # Initiaize AFESim and AFESamna objects
        self.init_AFEsim()
        self.init_AFESamna()

    def prepare_folders(self):
        """
        Prepare the folders for:
            - input data
            - results of the test
            - figures
        """
        folders = ["afe_test_resutls",f"chirp_test"]
        test_results_path = debug_path
        for name in folders:
            test_results_path = os.path.join(test_results_path, name)
            if not os.path.exists(test_results_path):
                os.mkdir(test_results_path)
        # Prepare input path
        input_data_path=os.path.join(test_results_path, "input_data")
        if not os.path.exists(input_data_path):
            os.mkdir(input_data_path)
        # Prepare results path
        output_path=os.path.join(test_results_path, "results")
        if not os.path.exists(output_path):
            os.mkdir(output_path)
        # Prepare figures path
        fig_path=os.path.join(test_results_path, "Figures")
        if not os.path.exists(fig_path):
            os.mkdir(fig_path)
        self.input_data_path = input_data_path
        self.output_path=output_path
        self.fig_path=fig_path

    def generate_chirp_file_name_tag(self,experiment_tag):
        """
        Generates the chirp filename using sampling frequency, fmin, fmax, and duration of the input signal.
        """
        filename = f"_fs{int(self.fs)}_fmin{self.fmin}_fmax{self.fmax}_duration_{self.duration_input_signal}"
        if experiment_tag:
            filename=filename+"_"+experiment_tag
        self.filename_tag=filename
    
    def prepare_input_data(self):
        """
        Look for an existing chirp signal with the specified parameters or generate a new one and save it for future experiments
        """
        wav_filename = "chirp_signal" + self.filename_tag + ".wav"
        input_data_filename = os.path.join(self.input_data_path,wav_filename)

        if not os.path.exists(input_data_filename):
            print("Chirp test data not found on the input path")
            print("Generating chirp data...")
            # generate the chirp signal
            chirpgen = ChirpGen(num_bits_Q=self.num_bits_Q,
                                fmin=self.fmin,
                                fmax=self.fmax,
                                period=self.duration_input_signal,
                                fs=self.fs,
                                )
            _,_, data_filename = chirpgen(filename=input_data_filename, duration=self.duration_input_signal)
            
            return data_filename
        else:
            self.chirp_data = input_data_filename
            return input_data_filename

    
    def load_data(self,add_silence_period):
        """
        Load the chirp signal data and adds a silence period at the beggining if add_silence_period is True
        """
        data_filename = self.prepare_input_data()
        sample_rate, data = wavfile.read(data_filename) 
        
        if add_silence_period:
            silence_period = np.zeros(sample_rate)
            data = np.concatenate((silence_period.astype(np.int16),data))
        
        self.input_data = data
        self.sample_rate = sample_rate
        
    
    def init_AFEsim(self):
        """
        Import and initialize the corresponding AFESim class for the device type (XyloA2 or XyloA3)
        """
        # Import the AFESim that corresponds to the device type
        if self.device_type == 'XyloA2':
            from rockpool.devices.xylo.syns61201.afe_sim_empirical import AFESim
            self.afesim = AFESim(fs=self.fs,
                                raster_period=AFESIM_A2_PARAMETERS['dt'],
                                add_noise= AFESIM_A2_PARAMETERS['add_noise'],
                                add_offset= AFESIM_A2_PARAMETERS['add_offset'],
                                add_mismatch= AFESIM_A2_PARAMETERS['add_mismatch'],
                                max_spike_per_raster_period= AFESIM_A2_PARAMETERS['max_spike_per_raster_period']
                    )

        elif self.device_type == 'XyloA3':
            from rockpool.devices.xylo.syns65302 import AFESimExternal
            self.afesim = AFESimExternal.from_specification(spike_gen_mode=AFESIM_A3_PARAMETERS['spike_gen_mode'],
                                                            dn_EPS=AFESIM_A3_PARAMETERS['dn_EPS'],
                                                            fixed_threshold_vec=AFESIM_A3_PARAMETERS['fixed_threshold_vec'],
                                                            rate_scale_factor=AFESIM_A3_PARAMETERS['rate_scale_factor'],
                                                            low_pass_averaging_window=AFESIM_A3_PARAMETERS['low_pass_averaging_window'], 
                                                            dt=AFESIM_A3_PARAMETERS['dt'])

    def init_AFESamna(self):
        """
        Import and initialize the corresponding AFESamna class for the device type (XyloA2 or XyloA3)
        """
        # Find xylo board
        xylo_board = find_xylo(self.device_type)
        # Import the init_AFESamna that corresponds to the device type
        if self.device_type == 'XyloA2':
            from rockpool.devices.xylo.syns61201 import AFESamna
            self.afesamna = AFESamna(device=xylo_board, 
                                     config=AFESAMNA_A2_PARAMETERS['config'], 
                                     dt=AFESAMNA_A2_PARAMETERS['dt'], 
                                     auto_calibrate=AFESAMNA_A2_PARAMETERS['auto_calibrate'],
                                     amplify_level=AFESAMNA_A2_PARAMETERS['amplify_level'],
                                     hibernation_mode=AFESAMNA_A2_PARAMETERS['hibernation_mode'])
            self.dt_AFE=AFESAMNA_A2_PARAMETERS['dt']
                                

        elif self.device_type == 'XyloA3':
            from rockpool.devices.xylo.syns65302 import AFESamna
            self.afesamna = AFESamna(device=xylo_board,
                                     config=AFESAMNA_A3_PARAMETERS['config'], 
                                     dt=AFESAMNA_A3_PARAMETERS['dt'],
                                     hibernation_mode=AFESAMNA_A3_PARAMETERS['hibernation_mode'],
                                     divisive_norm=AFESAMNA_A3_PARAMETERS['divisive_norm'],
                                     )
            self.dt_AFE=AFESAMNA_A3_PARAMETERS['dt']

    def evolve_afesim(self):
        """
        Evolve AFESim with the chirp input data and save the results
        """
        afesim_spikes,_,_ = self.afesim((self.input_data, self.sample_rate))

        # Save AFESim results
        afesim_filename = "AFESim_chirp_test_results" + self.filename_tag
        np.save(os.path.join(self.output_path, afesim_filename), afesim_spikes)
        print(f"AFESim chirp test with fmin:{self.fmin}, fmax:{self.fmax}, completed")

    def evolve_afesamna(self):
        """
        Evolve AFESamna with the chirp input data and save the results
        """
        duration, wave_obj = get_wave_object(audio_input_file=None, direct_data=(self.input_data,self.sample_rate))
        num_time_steps = int(duration/self.dt_AFE)  
        play_obj = wave_obj.play()
        afesamna_spikes, _, _ = self.afesamna.evolve(np.zeros([0, num_time_steps, 0]), record=True)
        play_obj.wait_done()
        del self.afesamna    

        # Save AFESamna results
        afesamna_spikes = np.asarray(afesamna_spikes)
        afesamna_filename = "AFESamna_chirp_test_results" + self.filename_tag
        np.save(os.path.join(self.output_path, afesamna_filename), afesamna_spikes)
            
        print(f"AFESamna chirp test with fmin:{self.fmin}, fmax:{self.fmax}, completed")
        
    def evolve_afe(self, mode='AFESim'):
        """
        Call evolve for the specified AFE mode (AFESim or AFESamna)
        """
        if mode=='AFESim':
            self.evolve_afesim()
        elif mode =='AFESamna':
            self.evolve_afesamna()
        else:
            raise ValueError("Unrecognized afe mode, only supporting AFESamna or AFESim") 
        
    def plot_comparison(self,save_fig=False,min_spikes=0, max_spikes=14,normalize = False):
        """
        Load and plot the chirp response of the AFESim and AFESamna.
        This plots aims to compare the outputs of the AFE in simulation vs the AFE in the chip.
        Ideally we want the two plots to have similar activity, otherwise the user can run the AFESamna experiment again and change, 
        for example, the background noise, or the distance between the xylo board and the speaker, or what they consider useful to figure out the best 
        setting for their data and application.
        """
        afesim_filename = "AFESim_chirp_test_results" + self.filename_tag + ".npy"
        afesamna_filename = "AFESamna_chirp_test_results" + self.filename_tag +".npy"
        afe_sim_sample=np.load(os.path.join(self.output_path, afesim_filename))
        afe_samna_sample=np.load(os.path.join(self.output_path, afesamna_filename))

        ch_sum_afe_sim = np.sum(afe_sim_sample, axis =0)
        ch_sum_afe_samna = np.sum(afe_samna_sample, axis =0)


        # -------------------------Figure settings -------------------------------- #
        ytick_labels = np.arange(16)
        figure_size = (15,5)
        # figure colors
        fig_colors = ["#0066cc","#730099"]
        # font sizes 
        fig_label_size = 12
        # columns and rows
        fig_columns = 3
        fig_rows = 1

        # ---------------------------------Figure  --------------------------------- #
        figure, axs = plt.subplots(fig_rows,
                        fig_columns,
                        figsize=figure_size,
                        facecolor='white')

        # set the spacing between subplots
        figure.subplots_adjust(left=0.1, wspace=0.2, hspace=0.4)

        # ----------------------------------- #
        # AFEsim
        # ----------------------------------- #
        image = axs[0].imshow(afe_sim_sample.T,
                              vmin = min_spikes,
                              vmax = max_spikes,
                              aspect='auto')
        axs[0].figure.colorbar(image)
        axs[0].set_title("AFESim", fontsize = fig_label_size)

        # ----------------------------------- #
        # AFESamna
        # ----------------------------------- #
        # if afe_rec_tool == "rockpool" :
        image = axs[1].imshow(afe_samna_sample.T,
                              vmin = min_spikes,
                              vmax = max_spikes,
                              aspect='auto')
        axs[1].figure.colorbar(image)
        axs[1].set_title("AFESamna", fontsize = fig_label_size)

        # ----------------------------------- #
        # Activity comparison
        # ----------------------------------- #
        if normalize:
            axs[2].plot(ch_sum_afe_sim[::-1]/np.max(ch_sum_afe_sim),ytick_labels, label = "AFESim", color = fig_colors[0])
            axs[2].plot(ch_sum_afe_samna[::-1]/np.max(ch_sum_afe_samna),ytick_labels, label = f"AFESamna ({self.device_type})", color = fig_colors[1])
        else:   
            axs[2].plot(ch_sum_afe_sim[::-1],ytick_labels, label = "AFESim", color = fig_colors[0])
            axs[2].plot(ch_sum_afe_samna[::-1],ytick_labels, label = "AFESamna", color = fig_colors[1])

        axs[2].legend(frameon=True, facecolor = "white",framealpha=1)
        axs[2].set_title(" Channel activity comparison", fontsize = fig_label_size)
        axs[2].set_xlabel("Spike sum", fontsize = fig_label_size)
        axs[2].spines[['right', 'top']].set_visible(False)
        axs[2].set_yticks(range(16))
        axs[2].set_yticklabels(ytick_labels[::-1], fontsize = fig_label_size-2)

        # ----------------------------------- #
        # Tick params
        # ----------------------------------- #
        for j in range(fig_columns):
            axs[j].set_ylabel('AFE channels',fontsize = fig_label_size)
            axs[j].grid(axis ="y", color="k", alpha = 0.5)
            if j != 2:
                axs[j].set_yticks(range(16))
                axs[j].set_yticklabels(ytick_labels, fontsize = fig_label_size-2)
                axs[j].set_xlabel('Time steps',fontsize = fig_label_size)

        fig_name="chirp"+self.filename_tag+f"_{self.device_type}"
        plt.suptitle(fig_name, fontsize = fig_label_size)
        if save_fig:
            plt.savefig(os.path.join(self.fig_path,fig_name))

        return figure

