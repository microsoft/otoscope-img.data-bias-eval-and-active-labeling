"""Smoke tests for the portable research environment."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "data_bias_evaluation_framework"
sys.path.insert(0, str(FRAMEWORK / "prepare_dataset"))
sys.path.insert(0, str(FRAMEWORK / "train_model"))

import data_aug
import prepare_binary_dataset
import train_model_binary


class EnvironmentSmokeTest(unittest.TestCase):
    """Exercise preprocessing, training, and restricted checkpoint loading."""

    def test_synthetic_training_and_checkpoint(self) -> None:
        """Train on synthetic images and restore the saved state dictionary."""
        torch.manual_seed(1)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "synthetic"
            image_dir.mkdir()
            Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(
                image_dir / "image.png"
            )
            frame = pd.DataFrame(
                {
                    "relative_file_path": ["/image.png", "/image.png"],
                    "source": ["synthetic", "synthetic"],
                    "binary_class": [0, 1],
                }
            )
            _, transform = data_aug.derive_transform(
                8, [0.5] * 3, [0.5] * 3, elastic_tf=False
            )
            dataset = prepare_binary_dataset.OtoDataset_Binary(
                frame, str(root), transform=transform
            )
            loader = DataLoader(dataset, batch_size=2, shuffle=False)
            model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            train_model_binary.train_model_binary(
                model,
                optimizer,
                nn.CrossEntropyLoss(reduction="none"),
                str(root / "output"),
                loader,
                loader,
                loader,
                num_epoch=1,
            )
            restored = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
            restored.load_state_dict(
                torch.load(root / "output" / "model.pt", weights_only=True)
            )
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
