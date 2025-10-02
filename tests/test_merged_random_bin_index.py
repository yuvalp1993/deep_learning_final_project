import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig
from typing import List, Optional, Tuple


@hydra.main(version_base="1.2", config_path=root / "configs/datamodule", config_name="merged_random_bin_index.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(cfg)
    datamodule.setup()


if __name__ == '__main__':
    main()