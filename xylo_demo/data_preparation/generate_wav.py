import os
import numpy as np
from scipy.io import wavfile

def generate_wav(in_path, out_path):

    data_dict  = np.load(in_path, allow_pickle=True).item()
    data, sr = data_dict['data'], data_dict['sample_rate']
    batch_size , _ = data.shape
    if not os.path.exists(out_path):
        os.mkdir(out_path)
    for s in range(batch_size):
        sample_name = f"sample_{str(s)}.wav"
        save_name = os.path.join(out_path,sample_name)
        sample = data[s,:]
        wavfile.write(save_name, sr, sample)
        


if __name__ == '__main__':

    # MODEL PATHS
    repo_path = "/Users/karla/Repositories/rare-sound-detection"
    partition = 'val'
    data_folder = os.path.join(repo_path, "array_data/")
    partition_folder = os.path.join(data_folder, f"{partition}_data")
    data_config_folder = '28616bf33829798b84af3d20f3a8d2837e30c6ea/'
    array_data_path = os.path.join(partition_folder,data_config_folder)
    audio_array_filename = os.path.join(array_data_path,"array_data.npy")

    aduio_array_path = f"{repo_path}/{partition_folder}/{audio_array_filename}"
    wav_path = os.path.join(array_data_path, "wav_files/")

    generate_wav(in_path = audio_array_filename,
                 out_path = wav_path)

