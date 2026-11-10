from dataclasses import dataclass, field
import pathlib
import json 
import os
import numpy as np
from typing import Optional, Callable
import librosa
import random
import hashlib
import logging
import glob

DATA_PATH = pathlib.Path(__file__).absolute().parent

def default_snrs():
    return [-5, 0, 5, 10, 15, 20, 25, 30]
@dataclass
class MIVIAAudioEvents:
    partition: str = "training"
    snrs: list = field(default_factory=default_snrs)
    sampling_freq: int = 16000
    percentage_train: float = 0.9
    percentage_val: float = 0.1
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None
    direct_config_file: str = None

    """
    :param partition: 'train', 'val', 'test'
    :param snrs: list with the snrs values used to generate dataset
    :param sampling_freq: the sampling frequency the data will be returned 
    :param percentage_train: length of train set
    :param percentage_val: length of validation set
    :param transform: transformation applied to signal data when item is loaded
    :param target_transform: transformation applied to target data when item is loaded
    """

    def __post_init__(self):
        # The data was modified using different SNRs.
        # The value in the dictionary 'noise_map' corresponds to the SNR used for that audio file
        # and the key corresponds to the number added to the filename to identify the modified audio file.
        self.noise_map = {"01": -5, 
                          "00": 0,
                          "1": 5,
                          "2": 10,
                          "3": 15,
                          "4": 20,
                          "5": 25,
                          "6": 30}
        
        # Similarly, the filename has a number between 1 and 4.
        # The dictionary value in 'label_map' corresponds to the descirptive name of the class, i.e 'gun shot'
        # and the key corresponds to the number added to the filename to identify the audio file.

        self.label_map = {"1": "Background",
                          "2": "Glass breaking",
                          "3": "Gun shot",
                          "4": "Scream"}

        # Set a fix seed for loading the files
        random.seed(123)

        # Verify the sum of the percentage for train and val is equal to 1
        # Note that the data was previously split and the test files were already selected.
        # Therefore, the user can not set a percentage for the test partition.
        if np.abs(self.percentage_train  + self.percentage_val - 1) > 1e-5:
            raise ValueError("percentages of training and validation set need to add to one")
        # Create hash from all arguments and initialize train, test, val configuration files
        # This hash name allow us to know if we have previously generated the dataset with the 
        # given parameters and avoid rendundaces when calling the dataset.
        self.config_str = self.create_config_str()
        if self.direct_config_file is None:
            self.config_file = self.create_config_filename()
        else:
            self.config_file = os.path.join(DATA_PATH,self.direct_config_file)
        # Load the data 
        self.filenames, self.labels, self.snr_per_sample = self.load_data()
        # Create access to the number of files
        self.nr_files = len(self.filenames)

    def create_config_str(self):
        """
        Creates a unique configuration string so we have control of the already separated data.
        All the fields in the dataclas are gathered by accessing 'self.__dataclass_fields__' and
        those fields that should not be part of the configuration string are removed.
        For example, when the configuration dictionary is created the first time, it will do it for both the train and 
        validation partition. When the user specifies the partition, however, this partition does not 
        make changes in the configuration dictionary and therefore, should be removed from the config string.

        Returns:
            config_str (str): string including all the parameters used to call the dataset
        """
        config_str = ""
        for field in self.__dataclass_fields__:
            if field not in [
                "transform",
                "target_transform",
                "partition",
            ]:
                config_str += field + str(getattr(self, field))

        return config_str

    def create_config_filename(self):
        """
        Uses the config_str to create a hash name for the json file that contains the configuration dictionary 
        holding the file paths of the dataset.
        Note that the same hash string will be added to the train_val config file and the test config file.
        The reason of saving two different json files for train-val and test is because if the dataset was called with the same
        parameters as in a previous call, but only the percentage partition changed (i.e from 80% train and 20% val to 90% train and 10% val),
        the change will not affect the test partition and should therefore not be generated again.

        Returns:
            filename (str): string with the filename of the json file containing the configuration.
        """
        if self.partition == "testing":
            filename = f"{DATA_PATH}/config_{hashlib.sha1(self.config_str.encode('utf-8')).hexdigest()}_test.json"
        else:
            filename = f"{DATA_PATH}/config_{hashlib.sha1(self.config_str.encode('utf-8')).hexdigest()}_train_val.json"
        return filename

    def load_data(self):
        """
        Finds the configuration file with the given parameters.
        If the configuration file does not exist, the function generates it by calling the 'partition_data' function
        or 'select_test_files' function depending on the parition specified by the user.

        Returns:
            files (list): filepaths of the partition
            labels (list): labels of the partition
            snrs (list): list of snrs used to call the dataset
        """
        try:
            with open(self.config_file) as f:
                if self.partition == "testing":
                    logging.info(f"\nLoading testing config file")
                else:
                    logging.info(f"\nLoading config file according to the percentage: train = {self.percentage_train} val = {self.percentage_val}")
                config = json.load(f)
                files, labels, snrs = self.format_config_file(config)
            
        except:
            if self.partition == "testing":
                logging.info(f"\nGenerating testing config file")
                self.select_test_files()
            else:
                logging.info(f"\nGenerating partition train:{self.percentage_train} val: {self.percentage_val}")
                self.partition_data()
            files, labels, snrs = self.load_data()

        return files, labels, snrs

    def transition_sample(self,partition,sample_idx,label_idx,line):
        """
        Removes the transition samples.
        The data is created using a overlaping sliding window. 
        This split of the data may results in a piece of the rare sound event to be present in a sample labeled as background.
        We make sure that this does not happen by removing the transition samples.

        Returns:
        (bool): True if the current sample is a transition sample that should not be included in the dataset, False otherwise
        """

        # Load the text file that includes the labels
        labels_file = np.loadtxt(f"{DATA_PATH}/data/groundtruth/{partition}/{sample_idx}.txt")
        if int(line) == 1:
            prev_label_idx = label_idx
            next_label_idx = labels_file[int(line)-1 + 1]
        elif int(line) == len(labels_file):
            prev_label_idx = labels_file[int(line)-1 - 1]
            next_label_idx = label_idx
        else:
            prev_label_idx = labels_file[int(line)-1 - 1]
            next_label_idx = labels_file[int(line)-1 + 1]

        # Check that the label of the current sample is equal to the previous and next sample
        # Also check that the current sample is not a background noise
        if prev_label_idx == label_idx and next_label_idx == label_idx:
            return False
        else:
            return True
    
    def select_test_files(self):
        """
        Gathers all the test filenames and writes them into the configuration-test json file.
        Note that for the label_idx we change the label because we want the labels to start from 0.
        Since the application is rare-sound detection, we prioritize the sounds by giving them the first
        lables. Hence, 'background' is given the last label. To achieve this re-labeling, we substract 2 
        from label_idx. 
        For example, a 'glass' sample with label_idx of 2 will now be 0.
        """
        config = {"testing": []}

        # gather all the test files 
        files = glob.glob(f"{DATA_PATH}/data/testing/**/*.wav", recursive=True)

        for i, fn in enumerate(files):
            fn_splits = fn.split("/")
            sample_idx, snr_idx, line = fn_splits[-1].split("_")
            line = line[:-4]
            snr = self.noise_map[snr_idx]
            if snr not in self.snrs:
                continue
            label_idx = np.loadtxt(f"{DATA_PATH}/data/groundtruth/testing/{sample_idx}.txt")[int(line)-1]

            if not self.transition_sample(partition="testing",
                                          sample_idx=sample_idx,
                                          label_idx=label_idx,
                                          line=line):
                label = self.label_map[str(int(label_idx))]
                # Change the label for background to be 3, this is to give rare-sounds priority in labeling 
                if label_idx == 1:
                    label_idx = 5
            
                config["testing"].append({"path": fn,
                                          "label_text": label,
                                          "label": int(label_idx)-2,
                                          "snr": snr}) 
        
        with open(self.config_file, "w") as f:
            json.dump(config, f)
    
    def format_config_file(self,config):
        """
        While the config file contains more information of the data.
        When calling the dataset, we are only interested in returning the filenames and labels.
        We have also decided to return the snrs in case this information is relevant in the future
        while training a model.

        Args:
            config (dict): dictionary with the dataset information

        Returns:
            files (list): filepaths of the partition
            labels (list): labels of the partition
            snrs (list): list of snrs used to call the dataset
        """
        files = []
        labels = []
        snrs = []
        partition_config = config[self.partition]
        for i in range(len(config[self.partition])):
            files.append(partition_config[i]["path"])
            labels.append(partition_config[i]["label"])
            snrs.append(partition_config[i]["snr"])
        
        return files,labels, snrs

    def partition_data(self):
        """
        Gathers all the train and validation filenames and writes them into the configuration-train-val json file.
        Note that for the label we change the label because we want the labels to start from 0.
        Since the application is rare-sound detection, we prioritize the sounds by giving them the first
        lables. Hence, 'background' is given the last label. To achieve this re-labeling, we substract 2 
        from label. 
        For example, a 'glass' sample with label of 2 will now be 0.        

        """
        data_info = []

        # gather all the training files 
        files = glob.glob(f"{DATA_PATH}/data/training/**/*.wav", recursive=True)

        for i, fn in enumerate(files):
            fn_splits = fn.split("/")
            sample_idx, snr_idx, line = fn_splits[-1].split("_")
            line = line[:-4] #remove the .wav from the line string
            snr = self.noise_map[snr_idx]
            if snr not in self.snrs:
                continue
            label_idx = np.loadtxt(f"{DATA_PATH}/data/groundtruth/training/{sample_idx}.txt")[int(line)-1]
            if not self.transition_sample(partition="training",
                                          sample_idx=sample_idx,
                                          label_idx=label_idx,
                                          line=line):

                label = self.label_map[str(int(label_idx))]
                # Change the label for background to be 3, this is to give rare-sounds priority in labeling 
                if label_idx == 1:
                    label_idx = 5
                
                data_info.append({"path": fn,
                                          "label_text": label,
                                          "label": int(label_idx)-2,
                                          "snr": snr}) 

        config = self.randomize_and_split_files(data_info)

        with open(self.config_file, "w") as f:
            json.dump(config, f)
    
    def randomize_and_split_files(self, data_info):
        """
        Randomize all the files in the training partition of the data and further splits into train and val
        for future model training using this dataset.

        Args:
            data_info (dict): dictionary including all the dataset that does not belong to the test files

        Returns:
            config (dict): dictionary including the dataset info split in train and val
        """
        # dictionary with list of filenames and labels for each partition
        config = {"training": [], "validation": []}

        # Open the config, and keep only some of the background samples
        label_count = np.zeros(4)
        new_data_info = []
        background_data = []
        for data in data_info:
            label = data['label']
            label_count[label]+=1
            if label != 3:
                new_data_info.append(data)
            else:
                background_data.append(data)
        
        # set number of files for validations and training
        n_files = len(new_data_info)
        n_val = int(self.percentage_val*n_files)

        # shuffle the files in the partition
        random_vector = np.arange(0,len(new_data_info),1)
        random.shuffle(random_vector)
        val_files = random_vector[:n_val]
        train_files = random_vector[n_val:]
        # add val files to the config file
        provisional_config_val = (np.asarray(new_data_info)[val_files]).tolist()
        # add train files to the config file
        provisional_config_train = (np.asarray(new_data_info)[train_files]).tolist()

        # The number of background samples will be an average of all the other smaples
        num_background_samples = int(np.mean(label_count[:3]))
        # shuffle the files in the partition
        random_vector = np.arange(0,len(background_data),1)
        random.shuffle(random_vector)
        background_data = (np.asarray(background_data)[random_vector[:num_background_samples]]).tolist()

        # set number of files for validations and training
        n_files = len(background_data)
        n_val = int(self.percentage_val*n_files)

        # shuffle the files in the partition
        random_vector = np.arange(0,len(background_data),1)
        random.shuffle(random_vector)
        val_files = random_vector[:n_val]
        train_files = random_vector[n_val:]
        # add val files to the config file
        provisional_config_val+=(np.asarray(background_data)[val_files]).tolist()
        # add train files to the config file
        provisional_config_train+=(np.asarray(background_data)[train_files]).tolist()

        # shuffle the files in the partition
        random_vector = np.arange(0,len(provisional_config_val),1)
        random.shuffle(random_vector)
        # add val files to the config file
        config[f"validation"] = (np.asarray(provisional_config_val)[random_vector]).tolist()
        # shuffle the files in the partition
        random_vector = np.arange(0,len(provisional_config_train),1)
        random.shuffle(random_vector)
        # add train files to the config file
        config[f"training"] = (np.asarray(provisional_config_train)[random_vector]).tolist()

        return config

    def __getitem__(self, item):
        label = self.labels[item]
        filename = self.filenames[item]
        signal, sampling_freq = librosa.core.load(filename,
                                                  sr=self.sampling_freq)
        snr = self.snr_per_sample[item]

        if signal.ndim == 1:
            signal = signal[None, ...] # Introduce a channel dimension
        if self.transform is not None:
            signal = self.transform(signal)
        if self.target_transform is not None:
            label = self.target_transform(label)

        return signal, label
            
    def __len__(self) -> int:
        return self.nr_files
            
