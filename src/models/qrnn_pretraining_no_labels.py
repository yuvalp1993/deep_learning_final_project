from typing import Any, List

import numpy as np
import torch
from pytorch_lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.utils import repackage_hidden


class QRNNSelfSupervisedModule(LightningModule):
    """
    QRNN Self-Supervised Pre-training Module.
    Uses reconstruction task (autoencoder-style) with MSE loss.
    Matches CFormer Run 2 self-supervised approach.
    Designed for batch_size_of_sample=1 (single reads).
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler = None,
        lr: float = 1e-4,
        clip: float = 0.25,
        alpha: float = 1,
        beta: float = 1,
        weight_decay: float = 1e-6,
        batch_size: int = 4096,
        batch_size_of_sample: int = 1,
    ):
        super().__init__()
        
        # Save hyperparameters
        self.save_hyperparameters(logger=False, ignore=["encoder"])

        self.encoder = encoder
        
        # Reconstruction head (initialized dynamically based on input size)
        self.pretraining_head = None
        
        # Loss function for reconstruction
        self.criterion = torch.nn.MSELoss()
        
        # Loss tracking only (no classification metrics for self-supervised)
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()

        print("="*60)
        print("QRNN SELF-SUPERVISED PRE-TRAINING MODULE")
        print("Task: Sequence Reconstruction (Autoencoder-style)")
        print("Loss: MSELoss")
        print("Mode: No labels - learns general cfDNA patterns")
        print("="*60)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for self-supervised reconstruction.
        x: [batch_size, batch_size_of_sample, seq_len]
        Returns: reconstructed sequence [batch_size * batch_size_of_sample, seq_len]
        """
        batch_size, num_reads, seq_len = x.shape
        x_reshaped = x.view(batch_size * num_reads, seq_len)
        
        # Transpose for RNN: [seq_len, batch]
        data = x_reshaped.transpose(0, 1)
        
        # Initialize hidden state
        bsz = batch_size * num_reads
        hidden = self.encoder.init_hidden(bsz)
        
        # Forward through QRNN encoder
        result, hidden, raw_outputs, outputs, output = self.encoder(
            input=data, 
            hidden=hidden,
            return_h=True,
            batch_size_of_sample=self.hparams.batch_size_of_sample,
            classification=True
        )
        
        # Get final hidden state for reconstruction
        final_hidden = hidden[-1]
        if final_hidden.dim() == 3:
            final_hidden = final_hidden.squeeze(0)  # [batch, nhid]
        
        # Initialize reconstruction head dynamically on first forward pass
        if self.pretraining_head is None:
            hidden_dim = final_hidden.shape[1]
            output_dim = seq_len  # Reconstruct full sequence
            self.pretraining_head = torch.nn.Linear(hidden_dim, output_dim).to(x.device)
            print(f"Initialized QRNN reconstruction head: {hidden_dim} -> {output_dim}")
        
        # Reconstruct the sequence
        reconstructed = self.pretraining_head(final_hidden)  # [batch, seq_len]
        
        return reconstructed

    def training_step(self, batch: Any, batch_idx: int):
        """Training step for self-supervised reconstruction."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        reconstructed = self.forward(x)
        
        # Prepare target (original input)
        batch_size, num_reads, seq_len = x.shape
        x_reshaped = x.view(batch_size * num_reads, seq_len)
        x_flat = x_reshaped.float()  # [batch, seq_len]
        
        # MSE loss between reconstructed and original
        loss = self.criterion(reconstructed, x_flat)
        
        # Log
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return loss

    def validation_step(self, batch: Any, batch_idx: int):
        """Validation step for self-supervised reconstruction."""
        x, y = batch[0], batch[1]
        
        # Forward pass
        reconstructed = self.forward(x)
        
        # Prepare target (original input)
        batch_size, num_reads, seq_len = x.shape
        x_reshaped = x.view(batch_size * num_reads, seq_len)
        x_flat = x_reshaped.float()  # [batch, seq_len]
        
        # MSE loss between reconstructed and original
        loss = self.criterion(reconstructed, x_flat)
        
        # Log
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return loss

    def on_validation_epoch_end(self):
        """Log validation metrics at epoch end."""
        val_loss = self.val_loss.compute()
        
        print(f"\n{'='*60}")
        print(f"EPOCH {self.current_epoch} VALIDATION RESULTS (QRNN Self-Supervised):")
        print(f"Validation Loss (MSE): {val_loss:.4f}")
        print(f"{'='*60}")

    def configure_optimizers(self):
        """Configure optimizer and scheduler using Hydra."""
        import hydra
        
        # Instantiate optimizer
        optimizer_config = self.hparams.optimizer
        if callable(optimizer_config):
            optimizer = optimizer_config(params=self.parameters())
        else:
            optimizer_partial = hydra.utils.instantiate(optimizer_config)
            optimizer = optimizer_partial(params=self.parameters())

        # Check if scheduler is configured
        if not hasattr(self.hparams, 'scheduler') or self.hparams.scheduler is None:
            return optimizer

        scheduler_config = self.hparams.scheduler

        # Instantiate scheduler
        if callable(scheduler_config):
            scheduler = scheduler_config(optimizer=optimizer)
        else:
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

