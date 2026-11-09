"""
Training and testing entry point for SNN experiments using PyTorch Lightning CLI.

This script provides a command-line interface for running training and testing
experiments with the TrainingRockpoolModule model and YourDataModule. Configuration
is managed via YAML files and automatically saved to MLFlow for each run.

Usage:
    # Training:
    python training_testing/train_snn.py fit --config config/train.yaml

    # Testing:
    python training_testing/train_snn.py test --ckpt_path=CKPT_PATH --config config/train.yaml

    # Debugging (automatically uses config when running under debugger):
    python training_testing/train_snn.py  # (with debugger attached)

Configuration:
    - Default config: config/train.yaml
    - Config is saved per run in MLFlow log directory under experiment_id/run_id/
    - Data module configuration is also saved to data.txt in the same location

Requirements:
    - PyTorch Lightning CLI
    - MLFlow logger configured in train.yaml
    - TrainingRockpoolModule (LightningModule) and YourDataModule classes
"""

import os
import sys
from typing import List, Optional
import shutil
import torch
from pytorch_lightning.cli import (
    LightningCLI,
    SaveConfigCallback,
    Trainer,
    LightningModule,
)

from data_module import YourDataModule
from training_module import TrainingRockpoolModule

# Path to the default configuration file
CONFIG_NAME = os.path.join("config", "train.yaml")
CONFIG_PATH = os.path.join(os.path.dirname(__file__), CONFIG_NAME)

# Set matrix multiplication precision for performance/memory trade-off
# "medium" uses TF32 on compatible GPUs (Ampere+) for faster matmul with slight precision loss
torch.set_float32_matmul_precision("medium")


class SaveConfigCallbackMLFlow(SaveConfigCallback):
    """
    Custom callback to save configuration files organized by MLFlow run.

    Extends SaveConfigCallback to move the saved config file into a subdirectory
    structure matching the MLFlow experiment and run IDs. Also saves data module
    configuration details to a separate data.txt file for reproducibility.

    Config file location after training:
        <log_dir>/<experiment_id>/<run_id>/config.yaml

    Data info location:
        <log_dir>/<experiment_id>/<run_id>/data.txt

    Attributes:
        config_filename (str): Name of the config file (inherited from parent).
    """

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """
        Save config file and reorganize it into MLFlow run directory structure.

        This method is called at the beginning of each stage (fit/test/validate).
        It first lets the parent class save the config to the root log directory,
        then moves it to a subdirectory named after the MLFlow experiment and run IDs.

        Args:
            trainer (Trainer): PyTorch Lightning trainer instance.
            pl_module (LightningModule): The LightningModule being trained/tested.
            stage (str): Current stage name ('fit', 'test', 'validate', etc.).
        """
        # Let the SaveConfigCallback save the config file to root log dir
        super().setup(trainer, pl_module, stage)

        # Move it to related run-id subdirectory
        config_source = os.path.join(trainer.log_dir, self.config_filename)
        config_destination = os.path.join(
            trainer.log_dir,
            trainer.logger.experiment_id,
            trainer.logger.run_id,
            self.config_filename,
        )
        shutil.move(config_source, config_destination)

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        """
        Save data module configuration details at the start of training.

        Writes data module settings (cache path, cache ID, or direct cached data flag,
        and config_data) to data.txt in the MLFlow run directory. This ensures
        complete reproducibility of the data loading configuration.

        Args:
            trainer (Trainer): PyTorch Lightning trainer instance.
            pl_module (LightningModule): The LightningModule being trained.
        """
        data_module = trainer.datamodule

        data_file = os.path.join(
            trainer.log_dir,
            trainer.logger.experiment_id,
            trainer.logger.run_id,
            "data.txt",
        )

        with open(data_file, "w") as f:
            if data_module.direct_cached_data is not None:
                f.write(f"direct_cached_data={data_module.direct_cached_data}\n")
            else:
                f.write(f"cache_path={data_module.cache_path}\n")
                f.write(f"cache_id={data_module.cache_id}\n")

            f.write(f"config_data={data_module.config_data}\n")


def cli_main(args: Optional[List[str]] = None):
    """
    Initialize and run the PyTorch Lightning CLI for training/testing.

    Creates a LightningCLI instance that automatically parses command-line arguments,
    loads configuration from YAML, and executes the appropriate command (fit/test).

    Args:
        args (Optional[List[str]]): Command-line arguments as a list. If None,
            uses sys.argv. Typically used for testing or programmatic invocation.

    Returns:
        LightningCLI: The CLI instance (returned for potential inspection).

    Example:
        cli_main(["fit", "--config", "config/train.yaml"])
        cli_main(["test", "--ckpt_path", "path/to/checkpoint.ckpt"])
    """
    cli = LightningCLI(
        model_class=TrainingRockpoolModule,
        datamodule_class=YourDataModule,
        save_config_callback=SaveConfigCallbackMLFlow,
        args=args,
    )


if __name__ == "__main__":
    # When running under a debugger, explicitly pass the config path
    # Otherwise, rely on default config or command-line arguments
    if sys.gettrace():
        config_path = CONFIG_PATH
        cli_main(args=["fit", "--config", config_path])
    else:
        cli_main()
