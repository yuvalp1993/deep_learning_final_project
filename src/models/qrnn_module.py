from typing import Any, List

import numpy as np
import torch
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy, ClasswiseWrapper

from src.models.components.utils import batchify, get_batch, repackage_hidden


class QRNNLitModule(LightningModule):
    """A LightningModule organizes your PyTorch code into 5 sections:

        - Computations (init).
        - Train loop (training_step)
        - Validation loop (validation_step)
        - Test loop (test_step)
        - Optimizers (configure_optimizers)

    Read the docs:
        https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        lr: float = 30,
        clip: float = 0.25,
        alpha: float = 2,
        beta: float = 1,
        weight_decay: float = 0.01,
        batch_size: int = 4,
        batch_size_of_sample: int = 4096,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # it also ensures init params will be stored in ckpt
        # encoder and decoder are already saved during checkpointing, so ignoring them
        self.save_hyperparameters(logger=False, ignore=["encoder", "decoder"])

        # loss function

        self.criterion = torch.nn.CrossEntropyLoss()
        self.encoder = encoder
        self.decoder = decoder
        self.train_acc = Accuracy()
        self.train_binary_acc = Accuracy()
        self.train_acc_classwise = ClasswiseWrapper(
            Accuracy(num_classes=5, average=None),
            labels=["healthy", "breast", "colorectal", "lung", "ovarian"],
        )

    @property
    def automatic_optimization(self):
        return False

    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so we need to make sure val_acc_best doesn't store accuracy from these checks
        self.encoder.reset()
        self.total_loss = 0
        self.hidden = self.encoder.init_hidden(
            self.hparams.batch_size * self.hparams.batch_size_of_sample
        )

    def training_step(self, batch: Any, batch_idx: int):
        optimizers = self.optimizers(use_pl_optimizer=False)
        data = torch.transpose(batch[0].view(-1, batch[0].size(2)), 0, 1)
        targets = batch[1].view(-1)
        for optimizer in optimizers:
            self.hidden = repackage_hidden(self.hidden)
            output, self.hidden, rnn_hs, dropped_rnn_hs, class_output = self.encoder(
                input=data, hidden=self.hidden
            )
            output, binary_output = self.decoder(hidden=self.hidden)
            raw_loss = self.criterion(output, targets)
            binary_targets = targets.clone()
            binary_targets[binary_targets != 0] = 1
            raw_loss = 0.5 * raw_loss + 0.5 * self.criterion(binary_output, binary_targets)
            loss = raw_loss
            # Activiation Regularization
            if self.hparams.alpha:
                loss = loss + sum(
                    self.hparams.alpha * dropped_rnn_h.pow(2).mean()
                    for dropped_rnn_h in dropped_rnn_hs[-1:]
                )
            # Temporal Activation Regularization (slowness)
            if self.hparams.beta:
                loss = loss + sum(
                    self.hparams.beta * (rnn_h[1:] - rnn_h[:-1]).pow(2).mean()
                    for rnn_h in rnn_hs[-1:]
                )
            # `clip_grad_norm` helps prevent the exploding gradient problem in RNNs / LSTMs.
            if self.hparams.clip:
                torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip)
            optimizer.zero_grad()
            self.manual_backward(loss)
            optimizer.step()
        # we can return here dict with any tensors
        # and then read it in some callback or in `training_epoch_end()` below
        # remember to always return loss from `training_step()` or else backpropagation will fail!
        assert loss.shape == torch.Size([]), f"loss got weird shape {loss.shape}"
        return {
            "loss": loss,
            "output": output,
            "binary_output": binary_output,
            "targets": targets,
            "binary_targets": binary_targets,
        }

    def training_epoch_end(self, outputs: List[Any]):
        # `outputs` is a list of dicts returned from `training_step()`
        pass

    def training_step_end(self, outputs: List[Any]):
        # log train metrics
        self.log("train_loss", outputs["loss"])
        self.train_acc(outputs["output"], outputs["targets"])
        self.log("train_acc", self.train_acc, on_step=True, on_epoch=True)
        self.train_binary_acc(outputs["binary_output"], outputs["binary_targets"])
        self.log("train_binary_acc", self.train_binary_acc, on_step=True, on_epoch=True)
        self.train_acc_classwise(outputs["output"], outputs["targets"])
        accs = self.train_acc_classwise.compute()
        for value in accs:
            self.log(f"train_acc_{value}", accs[value], on_step=True, on_epoch=True)

    def configure_optimizers(self):
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        See examples here:
            https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html#configure-optimizers
        """
        # Ensure the optimizer is optimizing params, which includes both the model's weights as well as the criterion's weight (i.e. Adaptive Softmax)
        enocder_optimizer = torch.optim.AdamW(
            self.encoder.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            eps=1e-06,
            weight_decay=self.hparams.weight_decay,
            amsgrad=False,
        )
        decoder_optimizer = torch.optim.AdamW(
            self.decoder.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            eps=1e-06,
            weight_decay=self.hparams.weight_decay,
            amsgrad=False,
        )
        return enocder_optimizer, decoder_optimizer
