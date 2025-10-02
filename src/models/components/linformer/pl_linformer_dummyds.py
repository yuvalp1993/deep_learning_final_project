import sys

import nlp
import pytorch_lightning as pl
import sh
import torch
import transformers
from absl import app, flags, logging
from components.linformer_pytorch import Linformer
from pytorch_lightning.utilities.cli import LightningCLI
from torch.utils.data import DataLoader, TensorDataset

flags.DEFINE_boolean("debug", False, "")
flags.DEFINE_integer("epochs", 15, "")
flags.DEFINE_integer("batch_size", 3, "")
flags.DEFINE_float("lr", 1e-1, "")
flags.DEFINE_float("seed", 1234, "")
flags.DEFINE_integer("dummy_seq_len", 4096, "")
flags.DEFINE_integer("dummy_ch", 128, "")

FLAGS = flags.FLAGS
# sh.rm('-r', '-f', 'logs')
# sh.mkdir('logs')


class LitLinformer(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = Linformer(
            input_size=FLAGS.dummy_seq_len,
            channels=FLAGS.dummy_ch,
            dim_d=FLAGS.dummy_ch,
            dim_k=64,
            dim_ff=64,
            nhead=8,
            depth=2,
            activation="gelu",
            checkpoint_level="C0",
            full_attention=True,
            include_ff=False,
            parameter_sharing="none",
        )
        self.loss = torch.nn.MSELoss()

    def prepare_data(self):
        data_points = 128
        x_tensor = torch.randn((128, FLAGS.dummy_seq_len, FLAGS.dummy_ch), dtype=torch.float32)
        y_tensor = torch.randn((128, FLAGS.dummy_seq_len, FLAGS.dummy_ch), dtype=torch.float32)
        self.train_ds = TensorDataset(x_tensor, y_tensor)
        data_points = 32
        x_tensor = torch.randn((128, FLAGS.dummy_seq_len, FLAGS.dummy_ch), dtype=torch.float32)
        y_tensor = torch.randn((128, FLAGS.dummy_seq_len, FLAGS.dummy_ch), dtype=torch.float32)
        self.test_ds = TensorDataset(x_tensor, y_tensor)

    def training_step(self, batch, batch_idx):
        logits = self.model(batch[0])
        loss = self.loss(logits, batch[1]).mean()
        return {"loss": loss, "log": {"train_loss": loss}}

    def validation_step(self, batch, batch_idx):
        logits = self.model(batch[0])
        loss = self.loss(logits, batch[1])
        return loss

    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_ds,
            batch_size=FLAGS.batch_size,
            drop_last=True,  # full batches
            shuffle=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_ds,
            batch_size=FLAGS.batch_size,
            drop_last=True,  # full batches
            shuffle=False,
        )

    def configure_optimizers(self):
        return torch.optim.SGD(
            self.parameters(),
            lr=FLAGS.lr,
        )


def main(_):
    pl.seed_everything(1234)
    model = LitLinformer()
    trainer = pl.Trainer(
        default_root_dir="logs",
        gpus=1,
        max_epochs=FLAGS.epochs,
        fast_dev_run=FLAGS.debug,
        logger=pl.loggers.TensorBoardLogger("logs/", name="linformer"),
    )
    trainer.fit(model)
    print("done")


if __name__ == "__main__":
    app.run(main)
