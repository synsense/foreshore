
import samna
import time
import os
import matplotlib.pyplot as plt
from scipy.io import wavfile
import numpy as np
import simpleaudio as sa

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

def get_config(mode, tr_wrap):
    xylo_config = samna.xyloAudio3.configuration.XyloConfiguration()
    xylo_config.operation_mode = mode
    xylo_config.debug.use_timestamps = False
    xylo_config.time_resolution_wrap = int(tr_wrap)

    # Choose PDM as input source.
    xylo_config.input_source = samna.xyloAudio3.InputSource.DigitalMicrophone
    # We need to set `clock_direction` to 1 (Xylo output), because there is no external clock.
    xylo_config.digital_frontend.pdm_preprocessing.clock_direction = 1
    xylo_config.digital_frontend.pdm_preprocessing.clock_edge = 0
    # Xylo clock frequency for PDM sampling can be influenced here.
    xylo_config.debug.sdm_clock_ratio = 24
    xylo_config.digital_frontend.filter_bank.dn_enable = True
    xylo_config.digital_frontend.filter_bank.use_global_iaf_threshold = True
    return xylo_config

def apply_config_blocking(source,xylo,config, sink):
    xylo.apply_configuration(config)

    # Communication with the device is asynchronous, so we don't know when the configuration is finished.
    # Normally this is not a problem, because events are guaranteed to be sent in order.
    # But for this script we want to let Xylo run for a specific amount of time, so we need to synchronise somehow,
    # the easiest way is to read a register and wait for the response.
    source.write([samna.xyloAudio3.event.ReadRegisterValue(address=0)])
    ready = False
    while not ready:
        events = sink.get_events_blocking(timeout=1000)
        for ev in events:
            if isinstance(ev, samna.xyloAudio3.event.RegisterValue) and ev.address == 0:
                ready=True
# ------------------------------------------------------------------ #
def return_afe_output(test_file, read_auto):
    # Open the device and connect the source and sink nodes so we can communicate with Xylo.
    board = samna.device.open_device("XyloAudio3TestBoard")
    xylo = board.get_model()
    source = samna.graph.source_to(xylo.get_sink_node())
    sink = samna.graph.sink_from(xylo.get_source_node())
    stopwatch = board.get_stop_watch()
    
    duration, wave_obj = get_wave_object(test_file)
    print(duration)

    # In Real-Time mode we have to specify a timestep duration.
    # Default clock frequency was not changed, so we use that to calculate `tr_wrap`.
    dt_s = 0.01 # 200 milliseconds
    board_config = samna.xyloAudio3.XyloAudio3TestBoardDefaultConfig()
    main_clock_frequency_hz = board_config.main_clock_frequency
    tr_wrap = main_clock_frequency_hz * dt_s

    auto_spikes = [list() for _ in range(16)]
    read_auto = read_auto
    if read_auto:
        # Configure Xylo in Recording mode and configure the timestep duration.
        xylo_config = get_config(samna.xyloAudio3.OperationMode.Recording, tr_wrap)
        apply_config_blocking(source,xylo,xylo_config,sink)
        # Once the configuration is set, the chip is already recording input.
        # But we want to define a clear time window in which we record, so we start the stopwatch to obtain event timesteps relative to this moment.
        # And also throw away any events we have received until now.
        stopwatch.start()
        sink.clear_events()

        # print("Start recording now...")
        play_obj = wave_obj.play()
        play_obj.wait_done()

        events = sink.get_events()

        xylo.apply_configuration(samna.xyloAudio3.configuration.XyloConfiguration())

        assert isinstance(events[-1], samna.xyloAudio3.event.Spike)
        last_timestep = events[-1].timestep
        for aus in auto_spikes:
            aus.extend([0 for _ in range(last_timestep+1)])
        for ev in events:
            if isinstance(ev, samna.xyloAudio3.event.Spike) and ev.timestep <= last_timestep:
                auto_spikes[ev.neuron_id][ev.timestep] = min(15, auto_spikes[ev.neuron_id][ev.timestep] + 1)

        return auto_spikes


if __name__ == "__main__":
    import sys
    # MODEL PATHS
    repo_path = "/Users/karla/Repositories/rare-sound-detection"
    # save_afe_results_path = f"{repo_path}/xylohdk_test_results/XyloAFE/"
    save_afe_results_path = f"{repo_path}/xylohdk_test_results/provisional/"

    # AUDIO PATHS
    partition = 'val'
    data_folder = os.path.join(repo_path, "array_data/")
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    wav_file_folder = os.path.join(audio_data_folder, "wav_files/")

    # Read treshold from terminal arguments
    i = int(sys.argv[1])
    print(" ")
    print(f"Start recording sample {i}")
    test_file = f"{wav_file_folder}sample_{i}.wav"
    name_afe_file = f"afe_sample_{i+4}"
    auto_spikes = return_afe_output(test_file = test_file, read_auto = True)
    auto_spikes = np.asarray(auto_spikes)
    np.save(save_afe_results_path+name_afe_file, auto_spikes)
    print(f"AFE sample {i} saved")