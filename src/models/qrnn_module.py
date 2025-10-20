from typing import Any, List

import hydra
import numpy as np
import torch
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy, ClasswiseWrapper, MeanMetric, MatthewsCorrCoef
from torchmetrics.classification import (
    F1Score,
    Precision,
    Recall,
    MulticlassROC,
    AUROC,
)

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
        scheduler: torch.optim.lr_scheduler = None,
        lr: float = 30,
        clip: float = 0.25,
        alpha: float = 2,
        beta: float = 1,
        weight_decay: float = 0.01,
        batch_size: int = 4,
        batch_size_of_sample: int = 4096,
        weights: List[float] = None,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # it also ensures init params will be stored in ckpt
        # encoder and decoder are already saved during checkpointing, so ignoring them
        self.save_hyperparameters(logger=False, ignore=["encoder", "decoder"])

        # loss function with optional class weights
        if weights is not None:
            weights_tensor = torch.tensor(weights, dtype=torch.float32)
            self.criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()
        
        self.encoder = encoder
        self.decoder = decoder
        
        # Full metrics suite for 7-class classification (matches CFormer)
        self.train_acc = Accuracy(task="multiclass", num_classes=7)
        self.val_acc = Accuracy(task="multiclass", num_classes=7)
        self.test_acc = Accuracy(task="multiclass", num_classes=7)
        
        self.train_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        self.val_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        self.test_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        
        self.train_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Breast Cancer", "Colorectal Cancer", "Lung Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Breast Cancer", "Colorectal Cancer", "Lung Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        
        self.val_precision_classwise = ClasswiseWrapper(
            Precision(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Breast Cancer", "Colorectal Cancer", "Lung Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_recall_classwise = ClasswiseWrapper(
            Recall(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Breast Cancer", "Colorectal Cancer", "Lung Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_f1_classwise = ClasswiseWrapper(
            F1Score(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Breast Cancer", "Colorectal Cancer", "Lung Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        
        self.val_roc = MulticlassROC(num_classes=7)
        self.val_auroc = AUROC(task="multiclass", num_classes=7)
        self.test_roc = MulticlassROC(num_classes=7)
        self.test_auroc = AUROC(task="multiclass", num_classes=7)

        # Loss tracking
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so we need to make sure val_acc_best doesn't store accuracy from these checks
        self.encoder.reset()
        self.total_loss = 0
        self.hidden = self.encoder.init_hidden(
            self.hparams.batch_size * self.hparams.batch_size_of_sample
        )

    def training_step(self, batch: Any, batch_idx: int):
        """Training step with QRNN-specific regularization."""
        data = torch.transpose(batch[0].view(-1, batch[0].size(2)), 0, 1)
        targets = batch[1].view(-1)
        
        self.hidden = repackage_hidden(self.hidden)
        
        # Forward through encoder
        output, hidden_states, rnn_hs, dropped_rnn_hs, class_output = self.encoder(
            input=data, hidden=self.hidden
        )
        
        # Update hidden states for next step
        self.hidden = hidden_states
        
        # Forward through decoder - PATIENT-LEVEL AGGREGATION
        # We have (seq_len, batch_size*batch_size_of_sample, nhid) from encoder
        # Need to aggregate to (batch_size, nhid) for patient-level prediction
        final_hidden_state = hidden_states[-1]  # (1, 8192, 64) or (8192, 64)
        if final_hidden_state.dim() == 3:
            final_hidden_state = final_hidden_state.squeeze(0)  # (8192, 64)
        
        # Reshape to (batch_size, batch_size_of_sample, nhid) then aggregate
        batch_size = self.hparams.batch_size
        batch_size_of_sample = self.hparams.batch_size_of_sample
        final_hidden_state = final_hidden_state.view(
            batch_size, batch_size_of_sample, -1
        )  # (2, 4096, 64)
        
        # Aggregate across reads (mean pooling)
        final_hidden_state = final_hidden_state.mean(dim=1)  # (2, 64)
        
        logits = self.decoder(final_hidden_state)  # (2, 7)
        
        # 7-class loss (removed binary classification)
        loss = self.criterion(logits, targets)
        
        # Activation Regularization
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
        
        # Metrics
        preds = torch.argmax(logits, dim=1)
        self.train_loss(loss)
        self.train_acc(preds, targets)
        self.train_mcc(preds, targets)
        self.train_acc_classwise(preds, targets)
        
        # Logging
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/mcc", self.train_mcc, on_step=False, on_epoch=True, sync_dist=True)
        
        accs = self.train_acc_classwise.compute()
        for value in accs:
            self.log(f"train/{value}", accs[value], on_step=True, on_epoch=True, sync_dist=True)
        
        return loss  # Automatic optimization handles backward pass
    
    def on_before_optimizer_step(self, optimizer):
        """Gradient clipping before optimizer step (for automatic optimization)."""
        if self.hparams.clip:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip)

    def validation_step(self, batch: Any, batch_idx: int):
        """Validation step - CRITICAL FOR MONITORING!"""
        data = torch.transpose(batch[0].view(-1, batch[0].size(2)), 0, 1)
        targets = batch[1].view(-1)
        
        # Initialize FRESH hidden state for validation (prevents leakage from training)
        hidden = self.encoder.init_hidden(data.size(1))
        
        # Forward through encoder
        output, hidden_states, rnn_hs, dropped_rnn_hs, class_output = self.encoder(
            input=data, hidden=hidden
        )
        
        # Forward through decoder - PATIENT-LEVEL AGGREGATION
        # We have (seq_len, batch_size*batch_size_of_sample, nhid) from encoder
        # Need to aggregate to (batch_size, nhid) for patient-level prediction
        final_hidden_state = hidden_states[-1]  # (1, 8192, 64) or (8192, 64)
        if final_hidden_state.dim() == 3:
            final_hidden_state = final_hidden_state.squeeze(0)  # (8192, 64)
        
        # Reshape to (batch_size, batch_size_of_sample, nhid) then aggregate
        # Note: batch_size from data, not self.hparams, to handle different val batch sizes
        batch_size_of_sample = self.hparams.batch_size_of_sample
        batch_size = final_hidden_state.size(0) // batch_size_of_sample
        final_hidden_state = final_hidden_state.view(
            batch_size, batch_size_of_sample, -1
        )  # (batch_size, 4096, 64)
        
        # Aggregate across reads (mean pooling)
        final_hidden_state = final_hidden_state.mean(dim=1)  # (batch_size, 64)
        
        logits = self.decoder(final_hidden_state)  # (batch_size, 7)
        
        # Loss
        loss = self.criterion(logits, targets)
        
        # Metrics
        preds = torch.argmax(logits, dim=1)
        self.val_loss(loss)
        self.val_acc(logits, targets)
        self.val_mcc(preds, targets)
        self.val_acc_classwise(logits, targets)
        self.val_precision_classwise(logits, targets)
        self.val_recall_classwise(logits, targets)
        self.val_f1_classwise(logits, targets)
        self.val_auroc(logits, targets)
        self.val_roc.update(logits, targets)
        
        # Logging
        self.log("val/loss", self.val_loss, sync_dist=True)
        self.log("val/acc", self.val_acc, on_step=True, on_epoch=True, sync_dist=True)
        self.log("val/mcc", self.val_mcc, on_step=False, on_epoch=True, sync_dist=True)
        
        return loss

    def on_validation_epoch_end(self):
        """Log validation metrics at epoch end."""
        val_loss = self.val_loss.compute()
        val_acc = self.val_acc.compute()
        val_mcc = self.val_mcc.compute()
        
        print(f"\n{'='*60}")
        print(f"EPOCH {self.current_epoch} VALIDATION RESULTS (QRNN):")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"Validation MCC: {val_mcc:.4f}")
        print(f"{'='*60}")
        
        # Log detailed metrics
        accs = self.val_acc_classwise.compute()
        precisions = self.val_precision_classwise.compute()
        recalls = self.val_recall_classwise.compute()
        f1s = self.val_f1_classwise.compute()
        aurocs = self.val_auroc.compute()

        for value in accs:
            self.log(f"val/{value}", accs[value], on_step=False, on_epoch=True, sync_dist=True)
        for value in precisions:
            self.log(f"val/precision_{value}", precisions[value], on_step=False, on_epoch=True, sync_dist=True)
        for value in recalls:
            self.log(f"val/recall_{value}", recalls[value], on_step=False, on_epoch=True, sync_dist=True)
        for value in f1s:
            self.log(f"val/f1_{value}", f1s[value], on_step=False, on_epoch=True, sync_dist=True)
        
        self.log("val/auroc", aurocs, on_step=False, on_epoch=True, sync_dist=True)

    def configure_optimizers(self):
        """Configure optimizer and optional scheduler."""
        # Use a single optimizer for all parameters
        optimizer = torch.optim.AdamW(
            self.parameters(),  # Optimize ALL parameters together
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            eps=1e-06,
            weight_decay=self.hparams.weight_decay,
            amsgrad=False,
        )
        
        # Add scheduler if specified in config
        if hasattr(self.hparams, 'scheduler') and self.hparams.scheduler is not None:
            scheduler_config = self.hparams.scheduler
            
            # Robustly create the final scheduler object
            if callable(scheduler_config):
                # Case: Already a partial object
                scheduler = scheduler_config(optimizer=optimizer)
            else:
                # Case: DictConfig - instantiate to get partial, then call it
                scheduler_partial = hydra.utils.instantiate(scheduler_config)
                scheduler = scheduler_partial(optimizer=optimizer)
            
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        
        return optimizer
