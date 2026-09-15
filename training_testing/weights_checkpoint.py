import os
import torch
from pytorch_lightning.callbacks import ModelCheckpoint


class WeightsOnlyCheckpoint(ModelCheckpoint):
    """
    Checkpoint callback that saves only model weights instead of a full Lightning checkpoint.

    The callback uses PyTorch Lightning's internal checkpoint connector to create the
    complete checkpoint dictionary, then saves only its ``state_dict`` to a ``.pt``
    file. Optimizer state, scheduler state, callback state, hyperparameters, and other
    checkpoint metadata are not persisted.

    The generated weights file uses the original checkpoint path with its extension
    replaced by ``.pt``. For example, ``model.ckpt`` becomes ``model.pt``.
    """
    def _save_checkpoint(self, trainer, filepath):
        # Get the full checkpoint dictionary Lightning would normally save
        checkpoint = trainer._checkpoint_connector.dump_checkpoint(
            weights_only=False
        )

        # Save only the model weights
        weights_path = os.path.splitext(filepath)[0] + ".pt"
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        torch.save(checkpoint["state_dict"], weights_path)

    def _remove_checkpoint(self, trainer, filepath: str) -> None:
        weights_path = os.path.splitext(filepath)[0] + ".pt"

        if os.path.exists(weights_path):
            os.remove(weights_path)

