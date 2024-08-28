import os
import numpy as np
from scipy.io import wavfile

def generate_wav(in_path, out_path):

    data_dict  = np.load(in_path, allow_pickle=True).item()
    data, sr = data_dict['data'], data_dict['sample_rate']
    batch_size , _ = data.shape
    if not os.path.exists(out_path):
        os.mkdir(out_path)
    # for s in range(batch_size):
    for s in range(100):
        sample_name = f"sample_{str(s)}.wav"
        save_name = os.path.join(out_path,sample_name)
        sample = data[s,:]
        wavfile.write(save_name, sr, sample)
        


if __name__ == '__main__':

    repo_path = "/home/karlaburelo/Repositories/rare-sound-detection"
    partition = 'test'
    partition_folder = f"{partition}_original_data"
    audio_array_filename = "rare_sound_3_second_samples.npy"

    aduio_array_path = f"{repo_path}/{partition_folder}/{audio_array_filename}"
    wav_path = f"{repo_path}/{partition_folder}/wav_files/"

    generate_wav(in_path = aduio_array_path,
                 out_path = wav_path)

