# Instantiate an AFE module, connected to a XyloAudio 3 HDK
import samna
import os
from scipy.io import wavfile
import numpy as np
import simpleaudio as sa

from utils.model_validation_utils import load_ckpt_into_backbone
import rockpool.devices.xylo.syns65302 as x
from rockpool.devices.xylo.syns65302 import config_from_specification
from rockpool.transform import quantize_methods as q
from rockpool.devices.xylo.syns65302.xylo_monitor import XyloMonitor

# ------------------------------------------------------------------ # 
def get_wave_object(test_file): 
        sample_rate, data = wavfile.read(test_file)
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
# ------------------------------------------------------------------ #
def get_trained_model_config(model,thr_out, return_th = False):
    model_graph = model.as_graph()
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

    xylo_conf , _, _ = config_from_specification(**spec)
    xylo_conf.input_source = samna.xyloAudio3.InputSource.DigitalMicrophone
    if return_th:
        return xylo_conf, spec['threshold_out']
    else:
        return xylo_conf 

# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import json

    # SYSTEM PATHS
    system = "ubuntu" #ubuntu or mac or demo
    partition = 'val'
    divisive_norm = True
    record_power = False
    data_config_id = "28616bf33829798b84af3d20f3a8d2837e30c6ea"

    if system == "mac":
        repo_path = "/Users/karla/Repositories/rare-sound-detection/"

        # MODEL PATHS
        # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
        # model_path = repo_path + "experiments/trained_checkpoints/8f654c3751c549fc81d900840ed11829/"
        # trained_model = f"{model_path}checkpoints/th=1.00.ckpt"

        # Model retrain for 13 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
        # model_path = repo_path + "experiments/trained_checkpoints/c9056b181d694a44aaee8cb5c254fb47/"
        # trained_model = f"{model_path}checkpoints/th=0.70.ckpt"

        # Model retrain for 13 ch witht 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
        model_path = repo_path + "experiments/trained_checkpoints/3c91b224580349f19b2eea18965a2d6c/"
        trained_model = f"{model_path}checkpoints/th=0.90.ckpt"

        # AUDIO PATHS
        data_folder = os.path.join(repo_path, "original_wav_files/")
        if partition == "train" or partition == "val":
            data_json_config = os.path.join(data_folder, f"config_{data_config_id}_train_val.json")
        elif partition == "test":
            data_json_config = os.path.join(data_folder, f"config_{data_config_id}_test.json")

    elif system == "ubuntu":
        repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

        # MODEL PATHS
        # Model retrain with divisive normalization but eliminating the transients at the begining of the sample
        # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/8f654c3751c549fc81d900840ed11829/"
        # trained_model = "checkpoints/epoch=468-acc_macro=0.9656-th=1.00.ckpt"

        # Model retrain for 13 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
        # model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/c9056b181d694a44aaee8cb5c254fb47/"
        # trained_model = "checkpoints/epoch=466-acc_macro=0.9650-th=0.70.ckpt"

        # Model retrain for 13 ch with 16 channels as input, with divisive normalization and eliminating the transients at the begining of the sample
        model_path = repo_path + "experiments/trained_checkpoints/afesim3_external/mlruns/952876130222250560/3c91b224580349f19b2eea18965a2d6c/"
        trained_model = "checkpoints/epoch=356-acc_macro=0.9718-th=0.90.ckpt"

        # AUDIO PATHS
        data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
        if partition == "train" or partition == "val":
            data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_train_val.json")
        elif partition == "test":
            data_json_config = os.path.join(data_repo_path, f"config_{data_config_id}_test.json")

    # ------------------------------------------------------------------------------------------------------------------------ #
    # Load model
    model, model_dt = load_ckpt_into_backbone(model_path, trained_model, reset_json=False)
    xylo_config = get_trained_model_config(model=model,thr_out=None)
    xylo_config.operation_mode = samna.xyloAudio3.OperationMode.RealTime

    with open(data_json_config) as f:
        config = json.load(f)

    if partition == "train":
        partition_data = config['train']
    elif partition == "val":
        partition_data = config['validation']
    elif partition == "test":
        partition_data = config['test']

    all_audio_samples = np.array([   0,    1,    4,    7,    8,   10,   11,   16,   23,   24,   26,
         29,   35,   37,   40,   49,   51,   56,   62,   64,   66,   67,
         78,   80,   81,   84,   86,   90,   92,   94,   99,  100,  110,
        111,  114,  116,  117,  121,  127,  130,  135,  139,  142,  143])
    
    # good_gun_samples = [1277,543,1602,1258,11]
    # good_scream_samples = [627,1760,616,1021,1233]
    # good_glass_samples = [208,45,1623,250,456]
    # other_samples = [10,20,30]
    # all_audio_samples = np.array(good_scream_samples + good_gun_samples + good_glass_samples)
    
    board = samna.device.open_device("XyloAudio3TestBoard")

    for i, data in enumerate(partition_data):
        test_file = data['path']
        sound_label = data['label']
        num_label = data['label_idx']
        # Create name of sample
        name_results_file = f"sample_{i}_label_{num_label}"
        if i in all_audio_samples:
            duration, wave_obj = get_wave_object(test_file)
            N = int((duration)/model_dt)
            sim_input_data = np.zeros((N,16))
            # Create XyloMonitor object
            xylo_monitor = XyloMonitor(device=board,config=xylo_config, dt=model_dt,
                                    output_mode='Spike',dn_active=divisive_norm,digital_microphone=True)
            play_obj = wave_obj.play()        
            output, _, rec = xylo_monitor.evolve(input_data = sim_input_data,record=False,record_power=record_power)
            play_obj.wait_done()
            model_output = np.asarray(output)
            spike_sum_per_neuron = np.sum(model_output, axis=0)
            print(f"Sample:{i}, label {num_label}:{sound_label}, output:{spike_sum_per_neuron}")
            del xylo_monitor
    # ------------------------------------------------------------------------------------------------------------------------ #
  
