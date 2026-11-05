import json
import random
import logging
import pathlib
import hashlib
import librosa
import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, Optional, Callable

DATA_PATH = pathlib.Path(__file__).absolute().parent.parent / "data"

"""
This is a template for a dataset. While the datamodule should only handle calling the partition, cacheing the data and returning the data,
the dataset should handle any other extra 'handling' of the data that is not exactly a pre-processing. For example, when we download a 
dataset, the labels sometimes come inside a metadata file, or a csv file, and we have to open those files to properly extract the labels. 
Another example is when the audios of a dataset are of different durations, when training with pytroch we need to form batches of data.
Hence, all the data samples have to be of the same shape. Now, one could argue that you can simply add a FixLength transform,
but imagine the case where the user wants to train with 3 second samples and samples are in the order of minutes, the user will essentially 'trash' 
57 seconds of a 1 minute sample. In the dataset, we will handle these cases where we will get the labels, split the data, and even create new 
labels. It will all depend on the data and the application. 
See branches rare-sound and baby-cry, to see examples of datastes and datamodules. These examples should give a better idea of what one can do 
at the dataset level.

"""


def default_classes():
    """
    Define the default classes to use for the dataset.
    Usually the class names are already specify in the dataset. In this case, we asume the dataset has classA, classB, classC.
    If the user does not want to use classC, for example, they can pass classes=["classA", "classB"] to the dataset.
    """
    return ["classA", "classB", "classC"]


def default_labels():
    """
    Defines a default numerical label to be used for each class during training.
    """
    return [1, 0, 2]


@dataclass
class YourDataset:
    transform: Optional[Callable] = None
    target_transform: Optional[Callable] = None
    sample_rate: int = 16000
    partition: str = "train"
    percentage_train: float = 0.8
    percentage_val: float = 0.1
    percentage_test: float = 0.1
    classes: list = field(default_factory=default_classes)
    label_id: list = field(default_factory=default_labels)
    return_data_statistics: bool = False

    """
        :param transform: transformation applied to signal data when item is loaded
        :param target_transform: transformation applied to target data when item is loaded
        :param sample_rate: the sampling frequency the data will be returned 
        :param partition: 'train', 'val', 'test'
        :param percentage_train: percentage of data to be used for training
        :param percentage_val: percentage of data to be used for validation
        :param percentage_test: percentage of data to be used for testing
        :param classes: list of class labels
        :param label_id: list with the labels to be used for each class in the default class
        :return_data_statistics: True (after loading the config file, the statistics of how many files are per class and partition will be displayed)
    """

    def __post_init__(self):
        # Set seed to garantee the same config file for multiple users of the dataset
        random.seed(123)
        # Verify that the percentages for train, val, and test sum to 1
        if (
            np.abs(
                self.percentage_train + self.percentage_val + self.percentage_test - 1
            )
            > 1e-5
        ):
            raise ValueError("percentages of train/val/test set need to add to one")
        if len(self.classes) != len(self.label_id):
            raise ValueError(
                "the label_id must contain a single value per class in the classes list"
            )
        # Create hash from all arguments and initialize train, test, val configuration files
        # This hash name allow us to know if we have previously generated the dataset with the
        # given parameters and avoid rendundaces when calling the dataset. (More details in the description of each function)
        self.config_str = self.create_config_str()
        self.config_file = self.create_config_filename()
        self.filenames, self.labels = self.load_data()
        self.nr_files = len(self.filenames)

    def create_config_str(self):
        """
        Creates a unique configuration string to have control of the already separated data.
        All the fields in the dataclas are gathered by accessing 'self.__dataclass_fields__' and
        those fields that should not be part of the configuration string are removed.
        For example, when the configuration dictionary is created the first time, it will do it for both the training and
        validation partition. When the user specifies the partition, however, this partition does not
        make changes in the configuration dictionary and therefore, should be removed from the config string.
        Observe that "transform" and "target_transform" are also ignore in this cofig string.
        The reason is because at the level of the dataset, we only care to end up with a dictionary that points out to the path
        of the audios and their label. Remember that these audios can be the ones the code modifies to split, for example, a 1 minute audio into many 3 second samples.
        We ignore the trasform for the config string because these are usually called during training, and for that, we use the datamodule.
        The location of the transformed and cached data will be specified in the cache string of the datamodule.

        How is this config string being used?
        The config string will become a hash string, which will be part of the name of the json file that has the dictionary of the paths and labels.
        These are some examples on how this decision could be benefitial:
        Let's say we want to split the data always in 0.8-0.1-0.1 for train-val-test. However, during training we try many transforms. We will essentially mix and match all the data.
        Instead, this apporach will lock the data that is always going to be used for training, validation and testing, regardless of the transformations we decide to use on the data later on
        Additionally, since this json file has the audio paths, if we would like to share our trained model to some collaborator and they wish to test it, we can simply shared this json config file
        so they can easily access the test data, or even if they want to train another model, they can easily use the same training data as we do.
        This apporach can also facilitates a post-training analysis, where we can, for example, catch which specific samples out model is failing.

        In conclusion, this approach of creating a unique hash line, will give us better control of how we split the data and speed the data loading proccess.

        Returns:
            config_str (str): string including all the parameters used to call the dataset
        """

        config_str = ""
        for field in self.__dataclass_fields__:
            # drop arguments that are not necessary to identify unique configuration
            if field not in [
                "transform",
                "target_transform",
                "partition",
                "return_data_statistics",
            ]:
                config_str += field + str(getattr(self, field))

        # This will only be a long string, later is converted to a combination of letters and numbers
        return config_str

    def sample_numbers_stat(self, cofig_file):
        """
        Returnsa summary of the number of files per class in each partition
        """
        class_statistics = {}
        for partition in cofig_file.keys():
            print(f"Parition {partition}:")
            class_statistics[partition] = {}
            for sound in self.classes:
                class_statistics[partition][sound] = 0
                for file_path in cofig_file[partition][0]:
                    if sound in file_path:
                        class_statistics[partition][sound] += 1

                print(f"Number of {sound} files: {class_statistics[partition][sound]}")
        self.class_statistics = class_statistics

    def create_config_filename(self):
        """
        Returns a json filename to be used to store the paths and labels of the data for each partition.
        It uses the previosuly computed config_str and coverts it into a hash string using hashlib.sha1()
        """
        filename = f"{DATA_PATH}/config_{hashlib.sha1(self.config_str.encode('utf-8')).hexdigest()}.json"
        return filename

    def randomize_files(self, config_file):
        """
        Randomizes the data files. This is important because in most cases we will read all the data of a single class at a time
        when, for example, splitting a 1 minute audio in many 3 second samples.
        """
        for partition_key in config_file.keys():
            random_vector = np.arange(0, len(config_file[f"{partition_key}"][0]), 1)
            random.shuffle(random_vector)
            # Shuffle the files in the partition
            config_file[f"{partition_key}"][0] = (
                np.asarray(config_file[f"{partition_key}"][0])[random_vector]
            ).tolist()
            # With the same random vector, shuffle the label id
            config_file[f"{partition_key}"][1] = (
                np.asarray(config_file[f"{partition_key}"][1])[random_vector]
            ).tolist()

        return config_file

    def load_data(self):
        """
        Tries to load the data and otherwise makes sure to run the necessary functions to return the json config file.
        For example, in the first run, the json file will not exist and the data needs to go through a splitting, assign a label, for example.
        Once the json file is generated, it returns the information of the data in each partition.

        Returns:
            files (list): filepaths of the partition
            labels (list): labels of the partition
        """
        try:
            with open(self.config_file) as f:
                logging.info(
                    f"\nLoading config file according to the percentage: train = {self.percentage_train} val = {self.percentage_val} test = {self.percentage_test}"
                )
                config = json.load(f)
                files, labels = self.format_config_file(config)
        except:

            logging.info(
                f"\nGenerating partition train:{self.percentage_train} val: {self.percentage_val} test = {self.percentage_test}"
            )
            self.partition_data()
            files, labels = self.load_data()

        return files, labels

    def partition_data(self):
        """
        Splits the data in training, validation and testing.
        The structure of this function will depend on the dataset. See branches rare-sound and baby-cry to have different examples on how to structure this function when having different datasets.
        In this function the user can, for example:
        - call another function to open a metadata file to read the labels.
        - call a split_audio function that takes one of the original samples of the dataset of duration >1 minute and split it into many 3 second samples, then assign the same label to all these new samples.
        - read a metadata that has time-step markings for multiple lables in a single audio file.

        """

        # dictionary with list of filenames and labels for each partition
        config = {"train": [[], []], "val": [[], []], "test": [[], []]}

        # for each class partition data
        for c, sound in enumerate(self.classes):
            logging.info(
                "\n---------------------------------------------------------------------------"
                + f"\nAccessing files from class {sound}"
                + f"\nLabel used for this class {self.label_id[c]}"
            )
        """
        In this section the user should access the data and pupulate the train, val  and test lists of the config dictionary.
        We then save the config file.
        """
        with open(self.config_file, "w") as f:
            json.dump(config, f)

        return config[self.partition]

    def __getitem__(self, item) -> Tuple[Tuple[np.ndarray, int], int]:
        """
        Access and return the transformed signal and label
        """
        label = self.labels[item]
        signal, sample_rate = librosa.core.load(
            self.filenames[item], sr=self.sample_rate
        )

        if signal.ndim == 1:
            # Introduce a channel dimension
            signal = signal[None, ...]
        if self.transform is not None:
            signal = self.transform(signal)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return signal, label

    def __len__(self) -> int:
        return self.nr_files
