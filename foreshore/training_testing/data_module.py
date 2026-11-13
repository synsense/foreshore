import os
import logging
import numpy as np
import pytorch_lightning as pl
from tonic import DiskCachedDataset
from torchvision.transforms import Compose
from typing import Callable, Iterable, Optional
from torch.utils.data import DataLoader, WeightedRandomSampler

"""
This script includes the general ForeshoreDataModule that you can use for training your model.
This module is based on LightningDataModule and includes extra useful functions to train a model for Xylo.
In the tutorial DataModule (/docs/tutorial_rare_sound/data_module_template.ipynb), we explain how to use the 
ForeshoreDataModule to build your own. In particular, we explain how to adapt the `_get_dataset()` function to your use-case.
Note that the DataModule calls an existing Dataset that you will also need to create.
Remember to import your dataset at the beginning of your DataModule

```
from your_dataset_repo.dataset import DATA_PATH, YourDataSet

```

See also the train_rare_sound tutorial (/docs/tutorial_rare_sound/train_rare_sound.ipynb) to see how the DataModule fits in the training pipeline.
"""

from foreshore.utils.cache_utils import create_config_str


class ForeshoreDataModule(pl.LightningDataModule):
    """
    Load and preprocess the data for a given dataset `DataSet`.
    Create data loaders for training/validation/testing, and applying optional transforms to the data.

    Args:
        batch_size_train (int): The number of data samples bundled up in one mini batch from the training partition.
        batch_size_val (int): The number of data samples bundled up in one mini batch from the validation partition.
        batch_size_test (int): The number of data samples bundled up in one mini batch from the testing partition.
        batch_class_distribution (list): percentages indicating the probability of each dataset class appearing in the batch
        params_dataset (int, optional): dataset parameters
        num_workers (int, optional): The number of threads for the dataloader. Defaults to 4.
        prefetch_factor (int, optional): The number of batches to preload.
            NOTE: If num_workers is set to 0, thixs has to be equal to 2. Defaults to 2.
        cache_dataset (bool, optional): save the cache or not (=True recommended). Defaults to True.
        reset_cache (bool, optional): reset the cache saved to the disk or not. Defaults to False.
        cache_path (Optional[str], optional): optional path for storing cache. By default cache is stored under the data package directory. Defaults to None.
        transform (Optional[Iterable[Callable]], optional): An optional list of callables that will be applied to each data sample. Defaults to None.
        target_transform (Optional[Iterable[Callable]], optional): An optional list of callables that will be applied to each label. Defaults to None.
        auto_balance_train_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a `WeightedRandomSampler` to the train dataloader which can solve the class im-balancing.. Defaults to True.
        auto_balance_val_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a `WeightedRandomSampler` to the validation dataloader which can solve the class im-balancing... Defaults to False.
        auto_balance_test_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a `WeightedRandomSampler` to the test dataloader which can solve the class im-balancing... Defaults to False.
        direct_cached_data (str, optional): direct path to the cached data. This option bypass the cache_path, which usually needs to recalculate the hash to open the correct data.
    """

    def __init__(
        self,
        batch_size_train: int,
        batch_size_val: int,
        batch_size_test: int,
        batch_class_distribution: list = [],
        params_dataset: dict = {},
        num_workers: int = 1,
        prefetch_factor: int = 2,
        cache_dataset: bool = True,
        reset_cache: bool = False,
        cache_path: Optional[str] = None,
        transform: Optional[Iterable[Callable]] = None,
        target_transform: Optional[Iterable[Callable]] = None,
        auto_balance_train_set: bool = False,
        auto_balance_val_set: bool = False,
        auto_balance_test_set: bool = False,
        direct_cached_data: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.batch_size_train = batch_size_train
        self.batch_size_val = batch_size_val
        self.batch_size_test = batch_size_test
        self.params_dataset = params_dataset
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.cache_dataset = cache_dataset
        self.reset_cache = reset_cache
        self.batch_class_distribution = np.array(batch_class_distribution)
        self.direct_cached_data = direct_cached_data

        """
        - Transform
        This is where the module will prepare the transformations
        In the config file, we have some trasnforms specified:
          transform:
            - class_path: tonic.audio_transforms.FixLength
              init_args:
                length: 48000
                axis: 1
        Lightning will make sure to get the transform from here and apply them to our data
        """

        transform = [] if transform is None else [*transform]
        target_transform = [] if target_transform is None else [*target_transform]

        logging.info(
            "Transforms applied:"
            + f"\nTransform\n\t{transform}"
            + f"\nTarget Transform\n\t{target_transform}"
        )

        self.transform = Compose(transform)
        self.target_transform = Compose(target_transform)

        # - Class balancing :  Weighted Random Sampler
        self.auto_balance_train_set = auto_balance_train_set
        self.auto_balance_val_set = auto_balance_val_set
        self.auto_balance_test_set = auto_balance_test_set

        logging.info(
            "Automatic Class Balancing via Weighted Random Sampler applied:"
            + f"\nTrain set\t{auto_balance_train_set}"
            + f"\nVal set\t{auto_balance_val_set}"
            + f"\nTest set\t{auto_balance_test_set}"
        )

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Called at the beginning of fit (train + validate), validate, testing, or predict. Lightning
        uses it.

        Args:
            stage (Optional[str], optional): either `'fit'`, `'validate'`, `'testing'`, or `'predict'`. Defaults to None
        """
        self.train_data, self.train_sample_weights = self._get_dataset(
            "train", self.auto_balance_train_set
        )
        self.val_data, self.val_sample_weights = self._get_dataset(
            "val", self.auto_balance_val_set
        )
        self.test_data, self.test_sample_weights = self._get_dataset(
            "test", self.auto_balance_test_set
        )

    def _get_dataset(self, partition: str, auto_balance: bool):
        """
        Prepare the dataset and make it ready for caching.
        This is where the dataset is called with the dataset parameters specified in the __init__,
        as well as the transforms.

        Args:
            partition (str): either `'training'`, `'validation'`, or `'testing'`

        Returns:
            Tuple[Union[DataSet, DiskCachedDataset], Optional[np.ndarray]]:
                dataset: a wrappper around `DataSet`  itself.
                Save the processed samples to hard-drive for the sake of re-usability.
                sample_weights: sample weights for `WeightedRandomSampler`
        """
        if partition not in ["train", "val", "test"]:
            raise ValueError(
                "Unrecognized partition: 'train', 'val' and 'test' available!"
            )

        dataset = YourDataSet(
            transform=self.transform,
            target_transform=self.target_transform,
            partition=partition,
            **self.params_dataset,
        )

        sample_weights = (
            self.__create_sample_weights(dataset, partition) if auto_balance else None
        )
        self.config_data = dataset.config_file
        if self.direct_cached_data:
            """
            If the user gives a direct path where to find the cache data, the dataset will be called with
            DiskCachedDataset. Observe that the cache_dir is built with the direct_cached_data and the
            current partition. Therefore, the direct cache path should look like:
            ├── 8745483948984y4
            │   ├── train
            │   │   ├── 0_0.hdf5
            │   │   ├── 1_0.hdf5
            │   │   ├── ...
            │   │   ├── ...
            │   ├── val
            │   │   ├── 0_0.hdf5
            │   │   ├── 1_0.hdf5
            │   │   ├── ...
            │   │   ├── ...
            │   ├── test
            │   │   ├── 0_0.hdf5
            │   │   ├── 1_0.hdf5
            │   │   ├── ...
            │   │   ├── ...

            Where the name of the folder "865fa4eea41e53c9c9a22a8b9b74c49c" comes from a hash generated based on the parameters used
            to call the dataset. More details about this on the section below.
            """
            cache_dir = os.path.join(self.direct_cached_data, partition)
            dataset = DiskCachedDataset(
                dataset=dataset,
                cache_path=cache_dir,
                reset_cache=self.reset_cache,
            )
        elif self.cache_dataset:
            """
            CACHEING
            This is an important part of training a model for Xylo. We need to cache the dataset, otherwise generating the data for each training loop will take a very long time.
            The main bottleneck is the AFEsim transform, which is currently not a parallelized process. You need the AFEsim transform as it transforms the data into the 16 channel data that xylo board requires as input.
            When we cache the data, the AFEsim samples will be saved so they can be called multiple times for as many training loops the user needs.
            However, this situation holds as long as the user uses the same parameters for the dataset as when the data was initially generated and cached.
            Let's see an example:
            You decide to train with samples of 10 seconds. In the config yaml file you might have something like this:
            ...
            ...
            ...
            params_dataset:
                {
                "sample_duration: 10"
                "sampling_freq": 16000,
                "percentage_train": 0.9,
                "percentage_val": 0.1
                }
            ...
            ...
            ...
            Then you are also specifying some transforms, for example:
            ...
            ...
            ...
            transform:
            - class_path: tonic.audio_transforms.FixLength
            init_args:
                length: 48000
                axis: 1

            - class_path: transforms.to_spike_transform.AFESim3
            init_args:
                fs: 16000
                dt: *dt

            - class_path:transforms.basic_transforms.SwapAxes
            ...
            ...
            ...
            The first time the user runs their training loop, the datamodule will apply these transforms and cache the data (while cache_dataset = True).
            The first training loop with this data will take time, due to AFESim.
            However, imagine the case where the user wants to train their model again but this time changing number of epoch, learning rate. Or they want to monitor
            more metrics. As long as they do not change the dataset parameters, the datamodule will continue finding the cache data,
            reducing significanlty the running time of the following training loops.

            How exaclty do we make sure to identify if the data has been cached or not:
            The function "create_config_str" will return a unique string (bunch of numbers and letters) according to the received parameters.
            Observe that "create_config_str" has access to all of the dataset parameters when we pass dataset.__dict__.
            "create_config_str" will internally create a very long stirng first, something like:

            "sample_duration_10_sampling_freq_16000_moreparams_more_params"

            Then, it will transform the string into a hex string. For example: "sample_duration_10_sampling_freq_16000_moreparams_more_params" will be --> 865fa4eea41e53c9c9a22a8b9b74c49c
            "87263hberjhrw8748b34" is the name we will use for the folder that contains the "sample_duration_10_sampling_freq_16000_moreparams_more_params" dataset.
            If the user then changes the duration of the samples to 5 seconds, the string will be "sample_duration_5_sampling_freq_16000_moreparams_more_params" and
            as a consequence the hex string will also change.

            However, there might be dataset parameters that can change without changing the data itslef. How do we deal with those parameters?
            We specify "not_cacheing_params". These are parameters that should not affect the caching.
            For example, when data module calls the training datset the dataset.__dict__ will contain partition="train" but if you call partition="val" the data transform should still be the same,
            there is no need to cache it again. We therefore need to ignore the parameters that do not affect cacheing.

            See the RareSoundDataModule example to explore which parameters we add to the "not_cacheing_params" list.
            This example should help the user understand why we set some parameters in  not_cacheing_params and how they can adapt it to their current dataset.

            """
            # - Cache ID: create cache id based on the parameters used in the dataset
            not_cacheing_params = ["partition", ..., ..., ..., ...]
            self.cache_id = create_config_str(
                params_dict=dataset.__dict__,
                not_cacheing_params=not_cacheing_params,
                cache_path=self.cache_path,
            )

            dataset = DiskCachedDataset(
                dataset=dataset,
                cache_path=self.__get_cache_dir(partition),
                reset_cache=self.reset_cache,
            )
        return dataset, sample_weights

    def _create_sample_weights(self, dataset, partition: str):
        """
        Process the dataset and obtain the sample weights, based on the number of samples available for each class.
        This process helps to balance the data.

        Args:
            dataset (DataSet): Target dataset
            partition (str): one of ["training", "validation", "testing"]

        Returns:
            np.ndarray: Sample weights for `WeightedRandomSampler`
        """
        sound_labels = np.array(dataset.labels)
        unique_sound_labels, num_samples_sound = np.unique(
            sound_labels, return_counts=True
        )

        # Set probabilities of the samples (do not need to add up to 1.0)
        sample_weights_sound = np.zeros_like(sound_labels, dtype=float)
        batch_call_probability = np.zeros_like(sound_labels, dtype=float)
        for label in unique_sound_labels:
            sample_weights_sound[sound_labels == label] = 1.0 / num_samples_sound[label]

            label_location = np.where(label == self.batch_class_distribution[:, 0])[0][
                0
            ]
            batch_call_probability[sound_labels == label] = (
                self.batch_class_distribution[label_location, 1]
            )

        sample_weights = batch_call_probability * sample_weights_sound

        return sample_weights

    def __get_cache_dir(self, partition: str) -> str:
        """
        Create a cache directory.

        Args:
            partition (str): subfolder name for a partition.

        Returns:
            str: a cache directory like `'/home/my_Datasets/DataSet/cache/865fa4eea41e53c9c9a22a8b9b74c49c/train'`
        """
        __dir = self.cache_path
        cache_dir = os.path.join(__dir, "cache", self.cache_id, partition)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        return cache_dir

    def __get_dataloader(
        self,
        dataset,  #: Union[YourDataSet, DiskCachedDataset],
        sample_weights: Optional[np.ndarray],
        shuffle: bool,
        batch_size,
    ) -> DataLoader:
        """
        Construct a dataloader with an optional `WeightedRandomSampler`

        Args:
            dataset (Union[DataSet, DiskCachedDataset]): the source dataset
            sample_weights (Optional[np.ndarray]): `WeightedRandomSampler` weights
            shuffle (bool): shuffle the sample order or not

        Returns:
            DataLoader: the dataloader for the partition "train", "val" or "test"
        """
        if sample_weights is not None:
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(dataset))
            shuffle = False
        else:
            sampler = None

        return DataLoader(
            dataset=dataset,
            num_workers=self.num_workers,
            batch_size=batch_size,
            prefetch_factor=self.prefetch_factor,
            shuffle=shuffle,
            sampler=sampler,
        )

    def train_dataloader(self) -> DataLoader:
        return self.__get_dataloader(
            self.train_data,
            self.train_sample_weights,
            shuffle=True,
            batch_size=self.batch_size_train,
        )

    def val_dataloader(self) -> DataLoader:
        return self.__get_dataloader(
            self.val_data,
            self.val_sample_weights,
            shuffle=False,
            batch_size=self.batch_size_val,
        )

    def test_dataloader(self) -> DataLoader:
        return self.__get_dataloader(
            self.test_data,
            self.test_sample_weights,
            shuffle=False,
            batch_size=self.batch_size_test,
        )
