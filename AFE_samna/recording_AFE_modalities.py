import samna
import os
from scipy.io import wavfile
import numpy as np
from record_afe_data_rockpool import get_wave_object
from rockpool.devices.xylo.syns65302 import AFESimExternal, AFESimPDM, AFESamna, AFESamnaPDM

board = samna.device.open_device("XyloAudio3TestBoard")
# ------------------------------------------------------------------ #
# MODEL PATHS
system = "mac" #ubuntu or mac or demo
partition = 'val'
dt_s = 0.009994
divisive_norm = True

if system == "mac":
    repo_path = "/Users/karla/Repositories/rare-sound-detection"

    # AUDIO PATHS
    data_folder = os.path.join(repo_path, "array_data/")
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
    audio_array_data = os.path.join(audio_data_folder, "array_data.npy")

elif system == "ubuntu":
    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection/"

    # AUDIO PATHS
    data_repo_path = "/opt/hdds/karla6/mivia-audio-events/"
    data_folder = os.path.join(data_repo_path, "array_data/")
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    audio_data_folder = os.path.join(partition_folder, "28616bf33829798b84af3d20f3a8d2837e30c6ea/")
    wav_file_folder = os.path.join(audio_data_folder, "wav_files/")
    audio_array_data = os.path.join(audio_data_folder, "array_data.npy")


save_afe_results_path = os.path.join(repo_path,"AFE_samna/AFE_recordings/")
# save_name_folder = os.path.join(save_afe_results_path,"AFEsamna_distances/")
# save_name_folder = os.path.join(save_afe_results_path,"AFEsamna_volumes/")
save_name_folder = os.path.join(save_afe_results_path,"AFE_comparisons/")

all_audio_samples = [16,16,1277,543,1602,1258,11]

# Instantiate AFE simualtors
# ------------------------------------------------------------------ #
fix_th = 33554432 # 33554432 or 2**27
val_dn_EPS = 32
# AFESimExternal
afesim_external_dn_on = AFESimExternal.from_specification(
                                                    select_filters=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                                    spike_gen_mode="divisive_norm",
                                                    fixed_threshold_vec = None,
                                                    rate_scale_factor=63,
                                                    low_pass_averaging_window=84e-3,
                                                    dn_EPS=val_dn_EPS,
                                                    dt=dt_s,
                                                )


# AFESimPDM
afesim_pdm_dn_on = AFESimPDM.from_specification(
                                                select_filters=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                                spike_gen_mode="divisive_norm",
                                                fixed_threshold_vec = None,
                                                rate_scale_factor=63,
                                                low_pass_averaging_window=84e-3,
                                                dn_EPS=val_dn_EPS,
                                                dt=dt_s,
                                            )

# AFESimExternal
afesim_external_dn_off = AFESimExternal.from_specification(
                                                        select_filters=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                                        spike_gen_mode="threshold",
                                                        fixed_threshold_vec = [fix_th for i in range(16)],
                                                        rate_scale_factor=63,
                                                        low_pass_averaging_window=84e-3,
                                                        dn_EPS=None,
                                                        dt=dt_s,
                                                    )

# AFESimPDM
afesim_pdm_dn_off = AFESimPDM.from_specification(
                                                select_filters=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                                spike_gen_mode="threshold",
                                                fixed_threshold_vec = [fix_th for i in range(16)],
                                                rate_scale_factor=63,
                                                low_pass_averaging_window=84e-3,
                                                dn_EPS=None,
                                                dt=dt_s,
                                            )

# distances = [10,30,50,70,90]
# distances = [210,210,210]
# volumes = [1,2,3,4,5,6,7,8]
# audio_samp = 1258
# for i, vol in enumerate(volumes):
for i, audio_samp in enumerate(all_audio_samples):
    print(f"Start recording sample {audio_samp}")
    test_file = os.path.join(wav_file_folder,f"sample_{audio_samp}.wav")
    duration, wave_obj = get_wave_object(test_file)
    N = int((duration)/dt_s)
    sample_rate, data = wavfile.read(test_file)

    # ------------------------------ #
    # DIVISIVE NORMLAIZATION: ON
    # ------------------------------ #

    # AFESimExternal
    # ------------------------------ #
    print(f"Simulating AFESimExternal")
    name_afe_file = f"afesimexternal_dn_on_sample_{audio_samp}"
    afesim_spikes,_,_ = afesim_external_dn_on((data, sample_rate))
    np.save(save_name_folder+name_afe_file, afesim_spikes)
    del afesim_spikes

    # AFESimPDM
    # ------------------------------ #
    print(f"Simulating AFESimPDM")
    name_afe_file = f"afesimpdm_dn_on_sample_{audio_samp}"
    __scale = 0.95
    afesim_spikes,_,rec_pdm = afesim_pdm_dn_on((data * __scale, sample_rate), record = True)
    np.save(save_name_folder+name_afe_file, afesim_spikes)
    del afesim_spikes

    # AFESamna
    # ------------------------------ #
    print(f"Running AFESamna")
    name_afe_file = f"afesamna_dn_on_sample_{audio_samp}"
    # name_afe_file = f"afesamna_dn_on_sample_{audio_samp}_vol{vol}_15cm_midvolmac"
    # name_afe_file = f"afesamna_dn_on_sample_{audio_samp}_{dist}cm"
    afesamna = AFESamna(device=board, dt = dt_s, divisive_norm=True)
    play_obj = wave_obj.play()
    audio_events, _, _ = afesamna.evolve(np.zeros([0, N, 0]), flip_and_encode=False)
    play_obj.wait_done()
    audio_events = np.asarray(audio_events)
    np.save(save_name_folder+name_afe_file, audio_events)
    del afesamna, audio_events

    # AFESamnaPDM
    # ------------------------------ #
    print(f"Running AFESamnaPDM")
    name_afe_file = f"afesamnapdm_dn_on_sample_{audio_samp}"
    input_pdm = (rec_pdm['0_PDMADC']['0_MicrophonePDM_output'] + 1) / 2
    afesamna_pdm = AFESamnaPDM(device=board, dt = dt_s, dn_active=True)
    afesamna_spikes,_,_ = afesamna_pdm(input_pdm, flip_and_encode=False)
    non_zero_columns = np.any(afesamna_spikes != 0, axis=1)
    new_afesamna_spikes = afesamna_spikes[non_zero_columns, :]
    np.save(save_name_folder+name_afe_file, new_afesamna_spikes)
    del afesamna_pdm, afesamna_spikes, new_afesamna_spikes


    # ------------------------------ #
    # DIVISIVE NORMLAIZATION: OFF
    # ------------------------------ #

    # AFESimExternal
    # ------------------------------ #
    print(f"Simulating AFESimExternal")
    name_afe_file = f"afesimexternal_dn_off_sample_{audio_samp}"
    afesim_spikes,_,_ = afesim_external_dn_off((data, sample_rate))
    np.save(save_name_folder+name_afe_file, afesim_spikes)
    del afesim_spikes

    # AFESimPDM
    # ------------------------------ #
    print(f"Simulating AFESimPDM")
    name_afe_file = f"afesimpdm_dn_off_sample_{audio_samp}"
    afesim_spikes,_,rec_pdm = afesim_pdm_dn_off((data, sample_rate), record = True)
    np.save(save_name_folder+name_afe_file, afesim_spikes)
    del afesim_spikes

    # AFESamna
    # ------------------------------ #
    print(f"Running AFESamna")
    name_afe_file = f"afesamna_dn_off_sample_{audio_samp}"
    afesamna = AFESamna(device=board, dt = dt_s, divisive_norm=False)
    play_obj = wave_obj.play()
    audio_events, _, _ = afesamna.evolve(np.zeros([0, N, 0]), flip_and_encode=False)
    play_obj.wait_done()
    audio_events = np.asarray(audio_events)
    np.save(save_name_folder+name_afe_file, audio_events)
    del afesamna, audio_events

    # AFESamnaPDM
    # ------------------------------ #
    print(f"Running AFESamnaPDM")
    name_afe_file = f"afesamnapdm_dn_off_sample_{audio_samp}"
    input_pdm = (rec_pdm['0_PDMADC']['0_MicrophonePDM_output'] + 1) / 2
    afesamna_pdm = AFESamnaPDM(device=board, dt = dt_s, dn_active=False)
    afesamna_spikes,_,_ = afesamna_pdm(input_pdm, flip_and_encode=False)
    non_zero_columns = np.any(afesamna_spikes != 0, axis=1)
    new_afesamna_spikes = afesamna_spikes[non_zero_columns, :]
    np.save(save_name_folder+name_afe_file, new_afesamna_spikes)
    del afesamna_pdm, afesamna_spikes, new_afesamna_spikes
