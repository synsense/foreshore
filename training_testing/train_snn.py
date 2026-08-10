"""To run an experiment.

1. Open your terminal
2. Set the current working directory to ``./rare-sound-detection``
3. Run this python script with ``config/train.yaml``

NOTE : Requirements are listed on ``README``

..  code-block:: bash
    :caption: Train an ``SynNet`` on Rare Sound dataset

    cd ./rare-sound-detection
    python training_testing/train_snn.py fit --config config/train.yaml

4. Quick testing, for custom tests see test_snn.py

    python training_testing/train_snn.py test --ckpt_path=CKPT_PATH --config config/train.yaml
```

- For debugging -

Run this file in debug mode, in that case, the arguments will be passed without CLI interface.
You can change `CONFIG_NAME` if the config file name you're using is different.

NOTE : In debug mode, do not use num_workers>1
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

from data_module import RaresoundsDataModule
from training_module import TrainingRockpoolModule

CONFIG_NAME = os.path.join("config", "train.yaml")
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


def cli_main(args: Optional[List[str]] = None):
    cli = LightningCLI(
        model_class=TrainingRockpoolModule,
        datamodule_class=RaresoundsDataModule,
        save_config_callback=SaveConfigCallbackMLFlow,
        args=args,
    )


if __name__ == "__main__":
    if sys.gettrace():
        cli_main(args=["fit", "--config", CONFIG_PATH])
    else:
        cli_main()
