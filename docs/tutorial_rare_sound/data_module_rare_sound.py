import os
import sys
import numpy as np
from pathlib import Path
from tonic import DiskCachedDataset
from typing import Callable, Iterable, Optional, Tuple, Union

repo_path = str(Path(__file__).parent.parent.parent)
sys.path.append(repo_path)
from mivia_audio_events.dataset import DATA_PATH, MIVIAAudioEvents
from utils.cache_utils import create_config_str
from training_testing.data_module import ForeshoreDataModule

class RaresoundsDataModule(ForeshoreDataModule):
    """Load and preprocess the ``MIVIAAudioEvents``. Create data loaders for
    train/val/test, and applying optional transforms to the data.

    Args:
        batch_size_train (int): The number of data samples bundled up in one mini batch from the train partition.
        batch_size_val (int): The number of data samples bundled up in one mini batch from the val partition.
        batch_size_test (int): The number of data samples bundled up in one mini batch from the test partition.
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
        auto_balance_train_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a ``WeightedRandomSampler`` to the train dataloader which can solve the class im-balancing.. Defaults to True.
        auto_balance_val_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a ``WeightedRandomSampler`` to the val dataloader which can solve the class im-balancing... Defaults to False.
        auto_balance_test_set (bool, optional): When you have an imbalanced classes after slicing the raw events, setting this as True will add a ``WeightedRandomSampler`` to the test dataloader which can solve the class im-balancing... Defaults to False.
    """

    def __init__(
        self,
        batch_size_train: int,
        batch_size_val: int,
        batch_size_test: int,
        batch_class_distribution: list=[],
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
        super().__init__(batch_size_train=batch_size_train,
                         batch_size_val=batch_size_val,
                         batch_size_test=batch_size_test,
                         batch_class_distribution=batch_class_distribution,
                         params_dataset=params_dataset,
                         num_workers=num_workers,
                         prefetch_factor=prefetch_factor,
                         cache_dataset=cache_dataset,
                         reset_cache=reset_cache,
                         transform=transform,
                         target_transform=target_transform,
                         auto_balance_train_set=auto_balance_train_set,
                         auto_balance_val_set=auto_balance_val_set,
                         auto_balance_test_set=auto_balance_test_set,
                         direct_cached_data=direct_cached_data)
        
        self.cache_path = (os.path.dirname(DATA_PATH) if cache_path is None else cache_path)

    def _get_dataset(
        self, partition: str, auto_balance: bool
    ) -> Tuple[Union[MIVIAAudioEvents, DiskCachedDataset], Optional[np.ndarray]]:
        """Prepare the dataset and make it ready for caching.

        Args:
            partition (str): either ``'train'``, ``'val'``, or ``'test'``

        Returns:
            Tuple[Union[MIVIAAudioEvents, DiskCachedDataset], Optional[np.ndarray]]:
                dataset: a wrappper around ``MIVIAAudioEvents`` or the ``MIVIAAudioEvents`` itself. Save the processed samples to hard-drive for the sake of re-usability.
                sample_weights: sample weights for `WeightedRandomSampler`
        """
        if partition not in ["train", "val", "test"]:
            raise ValueError(
                "Unrecognized partition: 'train', 'val' and 'test' available!"
            )

        dataset = MIVIAAudioEvents(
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
            cache_dir = os.path.join(self.direct_cached_data, partition)
            dataset = DiskCachedDataset(
                                        dataset=dataset,
                                        cache_path=cache_dir,
                                        reset_cache=self.reset_cache,
                                    )
        elif self.cache_dataset:
            # - Cache ID: create cache id based on the parameters used in the dataset
            not_cacheing_params = ['partition','config_str','config_file','filenames','labels','snr_per_sample','nr_files','noise_map','label_map']
            self.cache_id = create_config_str(params_dict = dataset.__dict__, not_cacheing_params = not_cacheing_params,cache_path = self.cache_path)

            dataset = DiskCachedDataset(
                dataset=dataset,
                cache_path=self.__get_cache_dir(partition),
                reset_cache=self.reset_cache,
            )
        return dataset, sample_weights

