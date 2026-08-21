
import os
import sys
import numpy as np
from pathlib import Path
from scipy.io import wavfile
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
                        }

AFESIM_A3_PARAMETERS = {'spike_gen_mode':'divisive_norm',
                        'dn_EPS': 32,
                        'fixed_threshold_vec':None,
                        'rate_scale_factor' :63,
                        'low_pass_averaging_window' : 84e-3,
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
    def __init__(self, device_type, duration_input_signal=2, add_silence_period=False):
        """
        Instantiates AFE_chirp_experiment
        Args:
            test_type (str): 
        """

        self.device_type = device_type
        self.duration_input_signal=duration_input_signal
        self.fs=CHIRP_PARAMETERS['fs']
        self.fmin=CHIRP_PARAMETERS['fmin']
        self.fmax=CHIRP_PARAMETERS['fmax']
        self.num_bits_Q=CHIRP_PARAMETERS['num_bits_Q']

        self.prepare_folders()
        # Load or generate chirp data
        self.load_data(add_silence_period=add_silence_period)
        # Initiaize AFESim and AFESamna objects
        self.init_AFEsim()
        self.init_AFESamna()

    def prepare_folders(self):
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
        self.input_data_path = input_data_path
        self.output_path=output_path
        
    def generate_chirp_file_name_tag(self):
        self.filename_tag = f"_fs{self.fs}_fmin{self.fmin}_fmax{self.fmax}_duration_{self.duration_input_signal}.wav"
    
    def prepare_input_data(self):
        wav_filename = "chirp_signal" + self.filename_tag
        input_data_path = os.path.join(self.input_data_path,wav_filename)

        if not os.path.exists(self.input_data_path):
            # generate the chirp signal
            chirpgen = ChirpGen(num_bits_Q=self.num_bits_Q,
                                fmin=self.fmin,
                                fmax=self.fmax,
                                period=self.duration_input_signal,
                                fs=self.fs,
                                )
            _,_, data_filename = chirpgen(filename=input_data_path, duration=self.duration_input_signal)
            return data_filename
    
    def load_data(self,add_silence_period):
        try:
            sample_rate, data = wavfile.read(self.input_data_path) 
        except:
            "Chirp test data not found on the input path"
            "Generating chirp data..."
            data_filename = self.prepare_input_data()
            sample_rate, data = wavfile.read(data_filename) 
        
        if add_silence_period:
            silence_period = np.zeros(sample_rate)
            data = np.concatenate((silence_period.astype(np.int16),data))
        
        self.input_data = data
        self.sample_rate = sample_rate
        
    
    def init_AFEsim(self):
        # Import the AFESim that corresponds to the device type
        if self.device_type == 'XyloA2':
            from rockpool.devices.xylo.syns61201.afe_sim_empirical import AFESim
            self.afesim = AFESim(fs=self.fs,
                                raster_period=self.dt_AFE,
                                add_noise= AFESIM_A2_PARAMETERS['add_noise'],
                                add_offset= AFESIM_A2_PARAMETERS['add_offset'],
                                add_mismatch= AFESIM_A2_PARAMETERS['add_mismatch'],
                                max_spike_per_raster_period= AFESIM_A2_PARAMETERS['max_spike_per_raster_period']
                    )

        elif self.device_type == 'XyloA3':
            from rockpool.devices.xylo.syns65302 import AFESimExternal
            self.afesim = AFESimExternal.from_specification(spike_gen_mode=AFESIM_A3_PARAMETERS['spike_gen_mode'],
                                                            dn_EPS=AFESIM_A3_PARAMETERS['dn_EPS'],
                                                            fixed_threshold_vec=AFESIM_A3_PARAMETERS['fixed_threshold'],
                                                            rate_scale_factor=AFESIM_A3_PARAMETERS['rate_scale_factor'],
                                                            low_pass_averaging_window=AFESIM_A3_PARAMETERS['low_pass_averaging_window'], 
                                                            dt=self.dt_AFE)

    def init_AFESamna(self):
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
                                

        elif self.device_type == 'XyloA3':
            from rockpool.devices.xylo.syns65302 import AFESamna
            self.afesamna = AFESamna(device=xylo_board,
                                     config=AFESAMNA_A3_PARAMETERS['config'], 
                                     dt=AFESAMNA_A3_PARAMETERS['dt'],
                                     hibernation_mode=AFESAMNA_A3_PARAMETERS['hibernation_mode'],
                                     divisive_norm=AFESAMNA_A3_PARAMETERS['divisive_norm'],
                                     )

    def evolve_afesim(self):
        afesim_spikes,_,_ = self.afesim((self.input_data, self.sample_rate))

        # Save AFESim results
        afesim_filename = "AFESim_chirp_test_results" + self.filename_tag
        np.save(os.path.join(self.output_path, afesim_filename), afesim_spikes)
        print(f"AFESim chirp test with fmin:{fmin}, fmax:{fmax}, completed")

    def evolve_afesamna(self):
        duration, wave_obj = get_wave_object(audio_input_file=None, direct_data=self.input_data)
        num_time_steps = int(duration/self.dt_AFE)  
        play_obj = wave_obj.play()
        afesamna_spikes, _, _ = self.afesamna.evolve(np.zeros([0, num_time_steps, 0]), record=True)
        play_obj.wait_done()
        del self.afesamna    

        # Save AFESamna results
        afesamna_spikes = np.asarray(afesamna_spikes)
        afesamna_filename = "AFESamna_chirp_test_results" + self.filename_tag
        np.save(os.path.join(self.output_path, afesamna_filename), afesamna_spikes)
            
        print(f"AFESamna chirp test with fmin:{fmin}, fmax:{fmax}, completed")
        
    def evolve_afe(self, mode='AFESim'):
        if mode=='AFESim':
            self.evolve_afesim()
        elif mode =='AFESamna':
            self.evolve_afesamna()
        else:
            raise ValueError("Unrecognized afe mode, only supporting AFESamna or AFESim") 
