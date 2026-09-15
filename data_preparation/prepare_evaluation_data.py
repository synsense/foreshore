import os
import sys
import yaml
import json
import numpy as np
from pathlib import Path
repo_path = str(Path(__file__).parent.parent)
sys.path.append(str(repo_path))
from training_testing.data_module import RaresoundsDataModule as DataModule

def prepare_evaluation_data(txt_file,partition,model_path):
    """
    During training we save the cache data path for the AFESim data for each partition.
    If a direct cache path was given to the data module, only direct_cached_data will be stored on the file.
    Otherwise, the data.txt file will contain the cache_path and cache_id.
    Once having the cache path and the configuration used during training, the code calls the DataModule
    to get all the samples from the give partition ('train', 'val', 'test')
    We format the data as a dictionary with 'data' and 'label' keys. XyloExperimentXyloSim and XyloExperimentXyloSamna expect this format.
    This dictionary will be saved in the correspoding experiment folder, this ensures the model is evaluated with the correct data.

    Args:
        txt_file (str): Path to the text file that was saved during training. This text file includes the paths for AFEsim data and original audio paths
        partition(str): Indicates the partition data to be used to evaluate the model. Options are: 'train', 'val', or 'test'
        model_path (str): Path to the trained model specifications and checkpoints
    """
    config_file=os.path.join(model_path, "config.yaml")
    data_path=os.path.join(model_path, "data/")
    save_name = f"{partition}_input_data.npy"
    with open(txt_file, "r") as f:
        data = dict(line.strip().split("=", 1) for line in f)

    if "direct_cached_data" in list(data.keys()):
        cache_dir = data["direct_cached_data"]
    else:
        cache_path = data["cache_path"]
        cache_id = data["cache_id"]

        cache_dir = os.path.join(cache_path, "cache", cache_id, partition)
    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    params_dataset = config["data"]["params_dataset"]

    # Set the data module
    dl = DataModule(
        batch_size_train = 100, batch_size_val = 10000, batch_size_test = 10000,
        params_dataset = params_dataset,
        cache_dataset=True, 
        direct_cached_data=cache_dir,
        reset_cache=False, 
    )
    dl.setup()

    if partition == 'test':
        dataloader = dl.test_dataloader()

    elif partition == 'val':
        dataloader = dl.val_dataloader()

    # We set the val and test batch size high so we can have a single batch with all the samples.
    # If your dataset is too big, you would generate more than one npy file containing your val/test samples.
    if len(dataloader) > 1:
        for i in range(len(dataloader)):
            save_path = os.path.join(data_path, f"{save_name}_batch_{i}")
            data_test, label_test = next(iter(dataloader))
            data['data'] =  data_test.squeeze().detach().numpy()
            data['label'] = label_test.squeeze().detach().numpy()
            np.save(save_path, data)

    elif len(dataloader) == 1:
        save_path = os.path.join(data_path, f"{save_name}")
        data_test, label_test = next(iter(dataloader))
        data['data'] =  data_test.squeeze().detach().numpy()
        data['label'] = label_test.squeeze().detach().numpy()
        np.save(save_path, data)

    else:
        raise Exception("Data loader is empty, please check your parameters") 
   
def prepare_audio_paths(txt_file,partition):
    """
    During training we save the cache data path for the AFESim data
    But also the config_data that points to the original audio paths in each partition. 
    The code expects a json file that has 3 keys:
    'train', 'val', and 'test'. The user needs to define which partition
    to use to get the audios and load them for the xyloMonitor_experiment

    Args:
        txt_file (str): Path to the text file that was saved during training. This text file includes the paths for AFEsim data and original audio paths
        partition(str): Indicates the partition data to be used to evaluate the model. Options are: 'train', 'val', or 'test' 
    """
    with open(txt_file, "r") as f:
        data = dict(line.strip().split("=", 1) for line in f)

    json_config = data["config_data"]
    with open(json_config) as f:
        config = json.load(f)
    partition_audio_paths = config[partition]

    return partition_audio_paths
