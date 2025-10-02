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

# from src.models.components.utils import repackage_hidden  # Not needed for standard LSTM


class QRNNLitModule(LightningModule):
    """
    RNN Lightning Module for single-read classification.
    Uses LSTM encoder (simpler alternative to QRNN).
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
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters(logger=False, ignore=["encoder", "decoder"])

        self.encoder = encoder
        self.decoder = decoder

        # Loss function
        self.criterion = torch.nn.CrossEntropyLoss()

        # Metrics for binary classification
        self.train_acc = Accuracy(task="multiclass", num_classes=2)
        self.val_acc = Accuracy(task="multiclass", num_classes=2)
        self.test_acc = Accuracy(task="multiclass", num_classes=2)
        
        self.train_mcc = MatthewsCorrCoef(task="multiclass", num_classes=2)
        self.val_mcc = MatthewsCorrCoef(task="multiclass", num_classes=2)
        self.test_mcc = MatthewsCorrCoef(task="multiclass", num_classes=2)
        
        self.train_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=2, average=None),
            labels=["healthy", "lung_cancer"],
        )
        self.val_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=2, average=None),
            labels=["healthy", "lung_cancer"],
        )
        
        self.val_precision_classwise = ClasswiseWrapper(
            Precision(task="multiclass", num_classes=2, average=None),
            labels=["healthy", "lung_cancer"],
        )
        self.val_recall_classwise = ClasswiseWrapper(
            Recall(task="multiclass", num_classes=2, average=None),
            labels=["healthy", "lung_cancer"],
        )
        self.val_f1_classwise = ClasswiseWrapper(
            F1Score(task="multiclass", num_classes=2, average=None),
            labels=["healthy", "lung_cancer"],
        )
        
        self.val_roc = MulticlassROC(num_classes=2)
        self.val_auroc = AUROC(task="multiclass", num_classes=2)
        self.test_roc = MulticlassROC(num_classes=2)
        self.test_auroc = AUROC(task="multiclass", num_classes=2)

        # Loss tracking
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

    @property
    def automatic_optimization(self):
        return False

    def on_train_start(self):
        """Initialize hidden state for LSTM."""
        # LSTM hidden state will be initialized in forward pass
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        # Convert integer input to float32 for LSTM
        x = x.float()
        
        # x shape: [batch_size, batch_size_of_sample, seq_len]
        # For single-read classification: [batch_size, 1, seq_len]
        batch_size, num_reads, seq_len = x.shape
        
        # Reshape to process all reads: [batch_size * num_reads, seq_len]
        x_reshaped = x.view(batch_size * num_reads, seq_len)
        
        # Reshape for LSTM: [batch_size * num_reads, seq_len] -> [seq_len, batch_size * num_reads, 1]
        # We need to add a feature dimension since LSTM expects [seq_len, batch, features]
        data = x_reshaped.unsqueeze(-1).transpose(0, 1)  # [seq_len, batch_size * num_reads, 1]
        
        # Forward through LSTM encoder
        lstm_out, (hidden, cell) = self.encoder(data)
        
        # Use the last hidden state for classification
        # hidden shape: [num_layers, batch_size * num_reads, hidden_size]
        last_hidden = hidden[-1]  # [batch_size * num_reads, hidden_size]
        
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
        
        # Convert to binary classification (0=healthy, 1=any cancer)
        targets[targets != 0] = 1
        
        # Loss
        loss = self.criterion(logits, targets)
        
        # Gradient clipping
        if self.hparams.clip:
            torch.nn.utils.clip_grad_norm_(self.parameters(), self.hparams.clip)
        
        # Manual optimization
        optimizer = self.optimizers()
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()
        
        # Metrics
        preds = torch.argmax(logits, dim=1)
        self.train_loss(loss)
        self.train_acc(preds, targets)
        self.train_mcc(preds, targets)
        self.train_acc_classwise(preds, targets)
        
        # Logging
        self.log("train/loss", self.train_loss, sync_dist=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train/mcc", self.train_mcc, on_step=False, on_epoch=True, sync_dist=True)
        
        return {"loss": loss, "preds": preds, "targets": targets}

    def validation_step(self, batch: Any, batch_idx: int):
        """Validation step."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        logits = self.forward(x)
        targets = y.view(-1).clone()
        targets[targets != 0] = 1
        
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
        
        return {"loss": loss, "preds": preds, "targets": targets}

    def test_step(self, batch: Any, batch_idx: int):
        """Test step."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        logits = self.forward(x)
        targets = y.view(-1).clone()
        targets[targets != 0] = 1
        
        # Loss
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
        """Configure optimizer and scheduler."""
        # Create the optimizer with the model parameters
        # self.hparams.optimizer is a partial function, so we call it with params
        optimizer = self.hparams.optimizer(params=self.parameters())
        
        if hasattr(self.hparams, 'scheduler') and self.hparams.scheduler is not None:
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
