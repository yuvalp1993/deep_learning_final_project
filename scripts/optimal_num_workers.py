import multiprocessing as mp
from pathlib import Path
from time import time

import hydra
import omegaconf
import pyrootutils

root = pyrootutils.setup_root(Path(__file__).parent, pythonpath=True)
cfg = omegaconf.OmegaConf.load(root / "configs" / "datamodule" / "random_bin_index.yaml")

for num_workers in range(2, mp.cpu_count(), 2):
    print(f"start: {num_workers}")
    cfg.num_workers = num_workers
    cfg.fast_dev_run = True
    module = hydra.utils.instantiate(cfg)
    module.setup()
    train_loader = module.train_dataloader()
    start = time()
    for epoch in range(1, 3):
        for i, data in enumerate(train_loader, 0):
            pass
    end = time()
    print(f"Finish with:{end - start} second, num_workers={num_workers}")
