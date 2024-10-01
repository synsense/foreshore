import numpy as np
import sys
import os
sys.path.append("/home/karlaburelo/Repositories/rare-sound-detection/")
from data_module import RaresoundsDataModule
from tonic.audio_transforms import FixLength
from thunder.audio.transforms.basic_transforms import SwapAxes

sample_length = 3
sampling_freq = 16000
# partition = 'test'
partition = 'test'

data = {}

data_folder= "/opt/hdds/karla6/mivia-audio-events/array_data/"
if not os.path.exists(data_folder):
    os.makedirs(data_folder)
partition_folder = os.path.join(data_folder, f"{partition}_data")
if not os.path.exists(partition_folder):
    os.makedirs(partition_folder)

params_dataset ={
      "sampling_freq": sampling_freq,
      "percentage_train":0.9,
      "percentage_val":0.1
    }

transform = [
    FixLength(length=int(sampling_freq * sample_length), axis=1),
    SwapAxes(),
]

dl = RaresoundsDataModule(
    batch_size_train = 15956, batch_size_val = 10000, batch_size_test = 10000,
    params_dataset = params_dataset,
    transform=transform,
    cache_dataset=False, 
    reset_cache=False, 
)
dl.setup()

if partition == 'test':
    dataloader = dl.test_dataloader()

elif partition == 'val':
    dataloader = dl.val_dataloader()

data_set_params = dataloader.dataset.config_file
save_folder = data_set_params.split('/')[-1].split('.json')[0].split('_')[1]
save_name = f"{save_folder}/array_dat__"

# We set the val and test batch size high so we can have a single batch with all the samples.
# If your dataset is too big, you would egenrate more than one npy file containing your val/test samples.
if len(dataloader) > 1:
    for i in range(len(dataloader)):
        save_path = os.path.join(partition_folder, f"{save_name}_batch_{i}")
        data_test, label_test = next(iter(dataloader))
        data['data'] =  data_test.squeeze().detach().numpy()
        data['label'] = label_test.squeeze().detach().numpy()
        data['sample_length'] = sample_length
        data['sample_rate'] = sampling_freq
        np.save(save_path, data)

elif len(dataloader) == 1:
    save_path = os.path.join(partition_folder, f"{save_name}")
    data_test, label_test = next(iter(dataloader))
    data['data'] =  data_test.squeeze().detach().numpy()
    data['label'] = label_test.squeeze().detach().numpy()
    data['sample_length'] = sample_length
    data['sample_rate'] = sampling_freq
    np.save(save_path, data)

else:
    print("Data loader is empty, please check your parameters")

   

