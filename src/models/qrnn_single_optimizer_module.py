from typing import Any, List

import numpy as np
import torch
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy, ClasswiseWrapper, MaxMetric, MeanMetric

from src.models.components.utils import repackage_hidden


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
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler = None,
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

        self.encoder = encoder
        self.decoder = decoder

        # loss function
        self.criterion = torch.nn.CrossEntropyLoss()

        # metric objects for calculating and averaging accuracy across batches
        self.train_acc = Accuracy()
        self.val_acc = Accuracy()
        self.train_acc_classwise = ClasswiseWrapper(
            Accuracy(num_classes=2, average=None),
            labels=["healthy", "breast"],
        )
        self.val_acc_classwise = ClasswiseWrapper(
            Accuracy(num_classes=2, average=None),
            labels=["healthy", "breast"],
        )

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()

        # for tracking best so far validation accuracy
        self.val_acc_best = MaxMetric()

    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so we need to make sure val_acc_best doesn't store accuracy from these checks
        self.val_acc_best.reset()

        # reset encoder, needed?
        self.encoder.reset()
        self.hidden = self.encoder.init_hidden(
            self.hparams.batch_size * self.hparams.batch_size_of_sample
        )

    def training_step(self, batch: Any, batch_idx: int):
        x, y = batch[0], batch[1]
        # forward
        data = torch.transpose(x.view(-1, x.size(2)), 0, 1)
        self.hidden = repackage_hidden(self.hidden)
        embed, self.hidden, rnn_hs, dropped_rnn_hs, class_output = self.encoder(
            input=data, hidden=self.hidden
        )
        logits = self.decoder(hidden=self.hidden)
        targets = y.view(-1).clone()
        targets[targets != 0] = 1
        # loss
        loss = self.criterion(logits, targets)
        # Activiation Regularization
        if self.hparams.alpha:
            loss = loss + sum(
                self.hparams.alpha * dropped_rnn_h.pow(2).mean()
                for dropped_rnn_h in dropped_rnn_hs[-1:]
            )
        # Temporal Activation Regularization (slowness)
        if self.hparams.beta:
            loss = loss + sum(
                self.hparams.beta * (rnn_h[1:] - rnn_h[:-1]).pow(2).mean() for rnn_h in rnn_hs[-1:]
            )
        # `clip_grad_norm` helps prevent the exploding gradient problem in RNNs / LSTMs.
        if self.hparams.clip:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip)
        assert loss.shape == torch.Size([]), f"loss got weird shape {loss.shape}"
        preds = torch.argmax(logits, dim=1)
        # log train metrics
        self.train_loss(loss)
        self.train_acc(preds, targets)
        self.train_acc_classwise(preds, targets)
        self.log("train/loss", self.train_loss, sync_dist=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, sync_dist=True)
        accs = self.train_acc_classwise.compute()
        for value in accs:
            self.log(f"train/{value}", accs[value], on_step=True, on_epoch=True, sync_dist=True)
        # we can return here dict with any tensors
        # and then read it in some callback or in `training_epoch_end()` below
        # remember to always return loss from `training_step()` or backpropagation will fail!
        return {
            "loss": loss,
            "preds": preds,
            "targets": targets,
        }

    def on_validation_start(self):
        # reset encoder, needed?
        self.encoder.reset()
        self.hidden = self.encoder.init_hidden(
            self.hparams.batch_size * self.hparams.batch_size_of_sample
        )

    def validation_step(self, batch: Any, batch_idx: int):
        x, y = batch[0], batch[1]
        # forward
        data = torch.transpose(x.view(-1, x.size(2)), 0, 1)
        self.hidden = repackage_hidden(self.hidden)
        embed, self.hidden, rnn_hs, dropped_rnn_hs, class_output = self.encoder(
            input=data, hidden=self.hidden
        )
        logits = self.decoder(hidden=self.hidden)
        targets = y.view(-1).clone()
        targets[targets != 0] = 1
        # Loss
        loss = self.criterion(logits, targets)
        assert loss.shape == torch.Size([]), f"loss got weird shape {loss.shape}"
        preds = torch.argmax(logits, dim=1)
        # log train metrics
        self.val_loss(loss)
        self.val_acc(preds, targets)
        self.val_acc_classwise(preds, targets)
        self.log("val/loss", self.val_loss, sync_dist=True)
        self.log("val/acc", self.val_acc, on_step=True, on_epoch=True, sync_dist=True)
        accs = self.val_acc_classwise.compute()
        for value in accs:
            self.log(f"val/{value}", accs[value], on_step=True, on_epoch=True, sync_dist=True)
        return {
            "loss": loss,
            "preds": preds,
            "targets": targets,
        }

    def training_epoch_end(self, outputs: List[Any]):
        pass
        # TODO: fix to work when validation is disabled
        # # `outputs` is a list of dicts returned from `training_step()`
        # acc = self.val_acc.compute()  # get current val acc
        # self.val_acc_best(acc)  # update best so far val acc
        # # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # # otherwise metric would be reset by lightning after each epoch
        # self.log("val/acc_best", self.val_acc_best.compute(), prog_bar=True)

    def configure_optimizers(self):
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        See examples here:
            https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html#configure-optimizers
        """
        # Ensure the optimizer is optimizing params, which includes both the model's weights as well as the criterion's weight (i.e. Adaptive Softmax)
        optimizer = self.hparams.optimizer(
            params=[
                {"params": self.encoder.parameters()},
                {"params": self.decoder.parameters(), "lr": 1e-05},
            ]
        )
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        return {"optimizer": optimizer}
