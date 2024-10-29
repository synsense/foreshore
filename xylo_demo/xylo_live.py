import numpy as np
import warnings
warnings.filterwarnings('ignore')
import samna
import os 
from scipy.io import wavfile
import simpleaudio as sa
import sys

sys.path.append("/home/karlaburelo/Repositories/rare-sound-detection/")
from xylosim_utils import load_ckpt_into_backbone
import rockpool.devices.xylo.syns65302 as x
from rockpool.devices.xylo.syns65302 import config_from_specification
from rockpool.transform import quantize_methods as q
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor
from xylohdk_utils import find_xylo
 
class XyloLive:
    afe_dt = 0.01

    def __init__(self, path_to_ckpt,trained_ckpt, input_type: str = 'audio', record_power=False) -> None:
        self.path_to_ckpt = path_to_ckpt
        self.ckpt = trained_ckpt
        self.input_type = input_type
        self.xylo_monitor = None
        self.record_power = record_power
        assert (self.input_type == 'audio' or self.input_type == 'array'), "input audio for deployment on xylo can be in the form of audio or array"

   
    def get_xylo_config(self, thr_out):
        self.model, self.dt = load_ckpt_into_backbone(self.path_to_ckpt, self.ckpt, reset_json=False)
        model_graph = self.model.as_graph()
        spec = x.mapper(model_graph, weight_dtype='float', threshold_dtype='float', dash_dtype='float')
        spec.update(q.channel_quantize(**spec))
        if thr_out is not None:
            # if only one value was given for the threshold out, we use the same for all the neurons
            print(f"Previous threhsold values: {spec['threshold_out']}")
            if (isinstance(thr_out, int)):
                spec['threshold_out'][:] = thr_out
            # if we got a list, we set the individual thresholds accordingly
            elif (isinstance(thr_out, list)):
                if len(thr_out) == len(spec['threshold_out']):
                    spec['threshold_out'] = thr_out
                else:
                    print("Threhsold out should either be a constant or a list with the lenght of the output neurons")
            print(f"New threshold values: {spec['threshold_out']}")

        self.xylo_conf , is_valid, message = config_from_specification(**spec)
        self.xylo_conf.input_source = samna.xyloAudio3.InputSource.DigitalMicrophone
        return self.xylo_conf 

    def get_xylo_monitor(self):
        self.xylo_node = find_xylo()
        self.xylo_conf.operation_mode = samna.xyloAudio3.OperationMode.RealTime
        self.xylo_monitor = XyloMonitor(device=self.xylo_node, config=self.xylo_conf, dt = self.dt, output_mode='Spike', dn_active = True, digital_microphone=True)
        self.xylo_monitor.apply_configuration(self.xylo_conf)
      
    def xylo_setup(self, thr_out = None, config = None, dt = None):
        if config is None:
            self.get_xylo_config(thr_out)
        else:
            self.xylo_conf = config
            self.dt = dt
            # print(self.xylo_conf.readout.weights)
        self.get_xylo_monitor()

    def run_model(self, duration):
        # N = int((duration)/self.afe_dt)
        N = int((duration)/self.afe_dt)
        self.xylo_monitor.reset_state()
        out, _, _ = self.xylo_monitor.evolve(record=False, record_power=self.record_power, read_timeout = duration)
        
        return out   

    def get_wave_object(self, test_file): 
        if self.input_type == 'audio':
            sample_rate, data = wavfile.read(test_file)
        else:
            sample_rate, data = test_file
        duration = int(len(data)/sample_rate) # in seconds
        n = data.ndim
        if data.dtype == np.int8:
            bytes_per_sample = 1
        elif data.dtype == np.int16:
            bytes_per_sample = 2
        elif data.dtype == np.int32:
            bytes_per_sample = 4     
        elif data.dtype == np.float32:
            bytes_per_sample = 4   
        else:
            raise ValueError("recorded audio should have 1 or 2 bytes per sample!")

        wave_obj = sa.WaveObject(
            audio_data= data,
            num_channels=data.ndim,
            bytes_per_sample=bytes_per_sample,
            sample_rate=sample_rate
        )  

        return duration,wave_obj   

if __name__ == "__main__":

    # MODEL PATHS
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"
    # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/bfcbbf287e4b4a6c8a9c909b8da17639/"
    # trained_model = "checkpoints/epoch=497-acc_macro=0.9684-th=0.70.ckpt"
    model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/120795146835229447/cf3b1784cc194f9f8a06df10bc9ddab1/"
    trained_model = "checkpoints/epoch=311-acc_macro=0.9690-th=0.80.ckpt"

    # AUDIO PATHS
    partition = 'val'
    data_folder= "/opt/hdds/karla6/mivia-audio-events/array_data/"
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    data_config_folder = '28616bf33829798b84af3d20f3a8d2837e30c6ea/wav_files/'
    wav_files = os.path.join(partition_folder, data_config_folder)

    # Create XyloLive object and set it up
    exp = XyloLive(path_to_ckpt = model_path, trained_ckpt= trained_model)
    exp.xylo_setup()

    good_gun_samples = [1277,543,1602,1258,11]
    good_scream_samples = [10,20,30,627,1760,616,1021,1233]
    good_glass_samples = [208,45,1623,250,456]
    all_audio_samples = np.array(good_scream_samples + good_gun_samples + good_glass_samples)

    # Open the wav files folder and start playing the audio files
    for i in all_audio_samples:
        test_file = os.path.join(wav_files,f"sample_{i}.wav")

        duration, wave_obj = exp.get_wave_object(test_file)
        play_obj = wave_obj.play()
        output = exp.run_model(duration)
        play_obj.wait_done()
        model_output = np.asarray(output)
        spike_sum_per_neuron = np.sum(model_output, axis=0)
        print(f"Sample:{i}, output:{spike_sum_per_neuron} ")   
