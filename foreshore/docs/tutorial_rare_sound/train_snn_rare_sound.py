"""
Training and testing entry point for SNN experiments using PyTorch Lightning CLI.

This script provides a command-line interface for running training and testing
experiments with the ThresholdSweep model and YourDataModule. Configuration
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
    - ThresholdSweep (LightningModule) and YourDataModule classes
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

from pathlib import Path
repo_path = str(Path(__file__).parent.parent.parent)
sys.path.append(str(repo_path))

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
from data_module_rare_sound import RaresoundsDataModule
from training_testing.training_module import ThresholdSweep

CONFIG_NAME = os.path.join("config", "train_rare_sound.yaml")

CONFIG_PATH = os.path.join(os.path.dirname(__file__), CONFIG_NAME)

torch.set_float32_matmul_precision("medium")


class SaveConfigCallbackMLFlow(SaveConfigCallback):
    """Saves the config file for each run seperately using MLFlow logger."""

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        # - Let the SaveConfigCallback save the config file to root log dir
        super().setup(trainer, pl_module, stage)

        # - Move it to related run-id subdirectory
        config_source = os.path.join(trainer.log_dir, self.config_filename)
        config_destination = os.path.join(
            trainer.log_dir,
            trainer.logger.experiment_id,
            trainer.logger.run_id,
            self.config_filename,
        )
        shutil.move(config_source, config_destination)

    def on_fit_start(self, trainer:Trainer, pl_module: LightningModule):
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
    cli =LightningCLI(
        model_class=ThresholdSweep,
        datamodule_class=RaresoundsDataModule,
        save_config_callback=SaveConfigCallbackMLFlow,
        args=args,
    )


def is_debugging():
    # 1. Check for older Python versions (< 3.12)
    if sys.gettrace() is not None:
        return True
    
    # 2. Check for modern Python versions (>= 3.12 PEP 669 Monitoring)
    try:
        # VS Code's debugger registers itself under the standard DEBUGGER_ID
        if sys.monitoring.get_tool(sys.monitoring.DEBUGGER_ID) is not None:
            return True
    except AttributeError:
        pass
        
    return False

if __name__ == "__main__":
    if is_debugging():
        config_path = CONFIG_PATH
        cli_main(args=["fit", "--config", config_path])
    else:
        cli_main()
