from typing import Any, List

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

from src.models.components.utils import repackage_hidden  # Needed for QRNN


class QRNNLitModule(LightningModule):
    """
    RNN Lightning Module for single-read classification.
    Uses QRNN encoder with custom RNNModel.
    Designed to work with batch_size_of_sample=1 (single reads).
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler = None,
        lr: float = 1e-3,
        clip: float = 0.25,
        alpha: float = 1,
        beta: float = 1,
        weight_decay: float = 1e-6,
        batch_size: int = 32,
        batch_size_of_sample: int = 1,
        weights: List[float] = None,
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters(logger=False, ignore=["encoder", "decoder"])

        self.encoder = encoder
        self.decoder = decoder

        # Loss function with optional class weights
        if weights is not None:
            weights_tensor = torch.tensor(weights, dtype=torch.float32)
            self.criterion = torch.nn.CrossEntropyLoss(weight=weights_tensor)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()

        # Metrics for 7-class classification (to match CFormer)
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

    # Using automatic optimization (cleaner and more standard)

    def on_train_start(self):
        """Initialize hidden state for QRNN."""
        # Reset QRNN hidden states
        if hasattr(self.encoder, 'reset'):
            self.encoder.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # x shape: [batch_size, batch_size_of_sample, seq_len]
        # For single-read classification: [batch_size, 1, seq_len]
        batch_size, num_reads, seq_len = x.shape
        
        # Reshape to process all reads: [batch_size * num_reads, seq_len]
        x_reshaped = x.view(batch_size * num_reads, seq_len)
        
        # Transpose for RNN: [seq_len, batch_size * num_reads]
        data = x_reshaped.transpose(0, 1)  # [seq_len, batch_size * num_reads]
        
        # Initialize hidden state for QRNN
        bsz = batch_size * num_reads
        hidden = self.encoder.init_hidden(bsz)
        
        # Forward through QRNN encoder
        # Returns: result, hidden1, raw_outputs, outputs, output
        result, hidden, raw_outputs, outputs, output = self.encoder(
            input=data, 
            hidden=hidden,
            return_h=True,
            batch_size_of_sample=self.hparams.batch_size_of_sample,
            classification=True
        )
        
        # Use the last hidden state for classification
        # For QRNN, hidden is a list of hidden states per layer
        if isinstance(hidden, list):
            # Get last layer's hidden state
            last_hidden = hidden[-1]
            if isinstance(last_hidden, tuple):  # LSTM-style (h, c)
                last_hidden = last_hidden[0]
            # Transpose if needed: [1, batch, hidden] -> [batch, hidden]
            if last_hidden.dim() == 3:
                last_hidden = last_hidden.squeeze(0)
        else:
            last_hidden = hidden
        
        # Forward through decoder (linear layer)
        logits = self.decoder(last_hidden)
        return logits

    def training_step(self, batch: Any, batch_idx: int):
        """Training step."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        logits = self.forward(x)
        
        # y shape: [batch_size, 1] -> flatten to [batch_size]
        targets = y.view(-1).clone()
        
        # Loss (7-class classification)
        loss = self.criterion(logits, targets)
        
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
        
        return loss  # Automatic optimization requires returning loss

    def validation_step(self, batch: Any, batch_idx: int):
        """Validation step."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        logits = self.forward(x)
        targets = y.view(-1).clone()
        
        # Loss (7-class classification)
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
        
        return {"loss": loss, "preds": preds, "targets": targets}

    def test_step(self, batch: Any, batch_idx: int):
        """Test step."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        logits = self.forward(x)
        targets = y.view(-1).clone()
        
        # Loss (7-class classification)
        loss = self.criterion(logits, targets)
        
        # Metrics
        preds = torch.argmax(logits, dim=1)
        self.test_loss(loss)
        self.test_acc(preds, targets)
        self.test_acc_classwise(preds, targets)
        self.test_auroc(logits, targets)
        
        # Logging
        self.log("test/loss", self.test_loss, sync_dist=True)
        self.log("test/acc", self.test_acc, on_step=True, on_epoch=True, sync_dist=True)
        
        return {"loss": loss, "preds": preds, "targets": targets}

    def configure_optimizers(self):
        """
        Configure optimizer and scheduler using Hydra.
        This is the definitive, robust version for all training modes.
        """
        import hydra
        
        # Robustly instantiate the optimizer
        optimizer_config = self.hparams.optimizer
        if callable(optimizer_config):
            # Case: Already a partial object (from checkpoint)
            optimizer = optimizer_config(params=self.parameters())
        else:
            # Case: DictConfig - instantiate to get partial, then call it
            optimizer_partial = hydra.utils.instantiate(optimizer_config)
            optimizer = optimizer_partial(params=self.parameters())

        # Check if a scheduler is configured
        if not hasattr(self.hparams, 'scheduler') or self.hparams.scheduler is None:
            return optimizer

        scheduler_config = self.hparams.scheduler

        # Robustly instantiate the scheduler
        if callable(scheduler_config):
            # Case: Already a partial object (from checkpoint)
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
    
    def on_before_optimizer_step(self, optimizer):
        """Gradient clipping before optimizer step (for automatic optimization)."""
        if self.hparams.clip:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip)
