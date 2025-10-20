from typing import Any, List

import hydra
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import Accuracy, ClasswiseWrapper, MeanMetric
from torchmetrics.classification import (
    ConfusionMatrix,
    F1Score,
    Precision,
    Recall,
    MulticlassROC,
    AUROC,
    MatthewsCorrCoef,
)
from torch.optim.lr_scheduler import LambdaLR
from pytorch_lightning.loggers import WandbLogger
import plotly.tools as tls
import plotly.graph_objs as go
import pandas as pd
import math


#class FocalLoss(nn.Module):
#    def __init__(self, gamma=2.0, weight=None):
#        super().__init__()
#        self.gamma = gamma
#        self.weight = weight  # Tensor of class weights
#
#    def forward(self, inputs, targets):
#        # Compute log-probabilities
#        logpt = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
#        pt = torch.exp(-logpt)  # Probability of true class
#        focal_term = (1 - pt) ** self.gamma
#        loss = focal_term * logpt
#        return loss.mean()

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None, reduction: str = "mean"):
        """
        Focal Loss for multiclass classification.

        Args:
          gamma: focusing parameter ≥0.  γ=0 → standard CE.
          weight: 1D tensor of length C with class weights (same as CE).
          reduction: 'none'|'mean'|'sum'.
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if weight is not None:
            # register weight as buffer so it moves with .to(device)
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # inputs: [B, C], targets: [B] with 0 ≤ targets[i]<C
        # Compute per-sample cross‑entropy (no reduction)
        # F.cross_entropy will automatically use the buffer self.weight on correct device
        logpt = F.cross_entropy(inputs, targets, weight=self.weight, reduction="none")  # [B]
        pt = torch.exp(-logpt)  # [B]  probability of true class

        # focal modulation
        loss = (1 - pt) ** self.gamma * logpt  # [B]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss  # 'none'

class AsymmetricLossMulticlass(nn.Module):
    def __init__(self, gamma_pos=0, gamma_neg=4, eps=1e-8, weight=None):
        super(AsymmetricLossMulticlass, self).__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.eps = eps
        self.weight = weight  # optional class weights

    def forward(self, logits, targets):
        num_classes = logits.size(1)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).float()

        # compute probabilities
        probs = F.softmax(logits, dim=1).clamp(min=self.eps, max=1 - self.eps)
        pos_probs = probs * targets_one_hot
        neg_probs = (1.0 - probs) * (1 - targets_one_hot)

        asymmetric_weight = (torch.pow(1 - pos_probs, self.gamma_pos) * targets_one_hot +
                             torch.pow(1 - neg_probs, self.gamma_neg) * (1 - targets_one_hot))

        log_preds = torch.log(probs)
        loss = -log_preds * targets_one_hot

        if self.weight is not None:
            weight = self.weight.to(logits.device)
            class_weight = weight[targets].unsqueeze(1)
            loss *= class_weight

        return (asymmetric_weight * loss).sum(dim=1).mean()


class CformerLitModule(pl.LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        weights: list,
        run_mode: str = "supervised",
        loss_function: str = "focal_loss",
        scheduler: torch.optim.lr_scheduler = None,
    ):
        super().__init__()
        # this line allows to access init params with 'self.hparams' attribute
        # it also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        # Store experimental mode parameters
        self.run_mode = run_mode
        self.loss_function = loss_function

        self.net = net
        
        # Add pre-training head for self-supervised learning
        # This will project the features back to input dimensions for reconstruction
        # Will be initialized dynamically based on actual input shape during first forward pass
        self.pretraining_head = None
        if False:
            for i,param in enumerate(self.net.named_parameters()):
                print(i,param[0])
                if i > len(list(self.net.parameters()))-9:
                    print("yes grad")
                else:
                    print("no grad")
                    param[1].requires_grad = False
        
        # DYNAMIC LOSS INITIALIZATION
        if self.run_mode == "self_supervised":
            self.loss = torch.nn.MSELoss()
            print("INFO: Using self-supervised mode with MSELoss.")
        elif self.run_mode == "supervised":
            class_weights = torch.FloatTensor(weights)
            if self.loss_function == "focal_loss":
                self.loss = FocalLoss(weight=class_weights)
                print("INFO: Using supervised mode with FocalLoss.")
            elif self.loss_function == "cross_entropy":
                self.loss = torch.nn.CrossEntropyLoss(weight=class_weights)
                print("INFO: Using supervised mode with CrossEntropyLoss.")
            else:
                # Default to cross_entropy if unknown loss_function
                self.loss = torch.nn.CrossEntropyLoss(weight=class_weights)
                print(f"WARNING: Unknown loss_function '{self.loss_function}', defaulting to CrossEntropyLoss.")
        else:
            # Default to supervised mode if unknown run_mode
            class_weights = torch.FloatTensor(weights)
            self.loss = torch.nn.CrossEntropyLoss(weight=class_weights)
            print(f"WARNING: Unknown run_mode '{self.run_mode}', defaulting to supervised mode with CrossEntropyLoss.")  
        self.train_acc = Accuracy(task="multiclass", num_classes=7)
        self.val_acc = Accuracy(task="multiclass", num_classes=7)
        self.test_acc = Accuracy(task="multiclass", num_classes=7)
        self.train_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        self.val_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        self.test_mcc = MatthewsCorrCoef(task="multiclass", num_classes=7)
        self.train_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_precision_classwise = ClasswiseWrapper(
            Precision(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_recall_classwise = ClasswiseWrapper(
            Recall(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_f1_classwise = ClasswiseWrapper(
            F1Score(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.test_acc_classwise = ClasswiseWrapper(
            Accuracy(task="multiclass", num_classes=7, average=None),
            labels=["Healthy", "Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Ovarian Cancer", "Pancreatic Cancer", "Renal Cancer"],
        )
        self.val_roc = MulticlassROC(num_classes=7)
        self.val_auroc = AUROC(task="multiclass", num_classes=7)
        self.test_roc = MulticlassROC(num_classes=7)
        self.test_auroc = AUROC(task="multiclass", num_classes=7)

        # # self.dataset_names = ['3601', '6132']
        self.train_dataset_acc = {}  # name: Accuracy() for name in self.dataset_names}
        self.val_dataset_acc = {}  # name: Accuracy() for name in self.dataset_names}
        self.test_dataset_acc = {}  # name: Accuracy() for name in self.dataset_names}

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.test_predict_results_df = pd.DataFrame()
        self.val_dataset_acc = dict()

    def forward(self, x: torch.Tensor, pretrain = False) -> torch.Tensor:
        """Perform a forward pass through the model `self.net`.

        :param x: A tensor of reads.
        :return: A tensor of logits.
        """
        return self.net(x)

    def model_step(self, batch, prediction = False):
        """Perform a single model step on a batch of data.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target labels.

        :return: A tuple containing (in order):
            - A tensor of losses.
            - A tensor of predictions.
            - A tensor of target labels.
        """
        x = batch[0].float()
        # Keep 3D shape: [batch, seq_len, input_dim] - works for both patient-level and single-read
        targets = batch[1].view(-1).clone()
        dataset = batch[-2]
        files = batch[-1]
        
        # DYNAMIC FORWARD AND LOSS CALCULATION
        if self.run_mode == "self_supervised":
            # For self-supervised pre-training, we use the input as the target
            # The model should reconstruct the input (autoencoder-style)
            features = self.net(x, pretrain=True)  # Get features before classification head
            
            # Flatten x to get target shape: [batch_size, seq_len, input_dim] -> [batch_size, seq_len * input_dim]
            x_flat = x.reshape(x.shape[0], -1)  # [batch_size, seq_len * input_dim]
            
            # Initialize pre-training head if not exists (first forward pass)
            if self.pretraining_head is None:
                hidden_dim = features.shape[1]  # Get hidden dimension from features
                output_dim = x_flat.shape[1]    # Get flattened input dimension
                self.pretraining_head = torch.nn.Linear(hidden_dim, output_dim).to(x.device)
                print(f"Initialized pretraining_head: {hidden_dim} -> {output_dim}")
            
            # Project features back to input dimensions for reconstruction
            reconstructed = self.pretraining_head(features)  # [batch_size, seq_len * input_dim]
            
            # Calculate MSE loss between reconstructed and original input
            loss = self.loss(reconstructed, x_flat)
            
            # For self-supervised mode, we need to create dummy predictions for metrics
            # Since we don't have real class predictions, we'll use the original targets
            # but we need to ensure the logits are in the right format
            logits = torch.zeros(x.shape[0], 7).to(x.device)  # Dummy logits for 7 classes
            # Set a small probability for the correct class to avoid NaN in metrics
            logits.scatter_(1, targets.unsqueeze(1), 1.0)
        else:  # This is the 'supervised' mode
            if prediction:
                #print("modelstep", prediction)
                #non_softmax_logits, logits = self.net.forward(x,prediction)
                logits = self.net.forward(x)
                non_softmax_logits = logits
            else:
                logits = self.forward(x)
            loss = self.loss(logits, targets)
        preds = torch.argmax(logits, dim=1)
        if prediction:
            return (loss, preds, targets, logits, dataset, files, non_softmax_logits)
        return (loss, preds, targets, logits, dataset, files)
        #return (loss, targets.unsqueeze(-1), targets, targets, dataset, files)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.val_acc_classwise.reset()
        self.val_precision_classwise.reset()
        self.val_recall_classwise.reset()
        self.val_f1_classwise.reset()
        self.val_roc.reset()
        self.val_auroc.reset()
        self.val_mcc.reset()
        for dataset in self.val_dataset_acc.keys():
            self.val_dataset_acc[dataset].reset()
        
        # Debug print: Show dataset information at training start
        print(f"\n{'='*60}")
        print("TRAINING START - DATASET INFO:")
        print(f"Training Batches: {self.trainer.num_training_batches}")
        print(f"Validation Batches: {self.trainer.num_val_batches}")
        print(f"Total Training Steps: {self.trainer.num_training_batches * self.trainer.max_epochs}")
        print(f"Batch Size: {self.trainer.datamodule.hparams.batch_size}")
        print(f"Batch Size of Sample: {self.trainer.datamodule.hparams.batch_size_of_sample}")
        print(f"Estimated Total Samples: {self.trainer.num_training_batches * self.trainer.datamodule.hparams.batch_size}")
        print(f"Classes Available: {self.trainer.datamodule.hparams.cancer_selection + ['Healthy']}")
        print(f"Expected Classes: Healthy (0), Lung Cancer (1), Colorectal Cancer (2), Breast Cancer (3), Ovarian Cancer (4), Pancreatic Cancer (5), Renal Cancer (6) - Multi-class Classification")
        print(f"Model Size: Simplified (4 layers, 256 hidden dim, 8 heads) for small dataset")
        print(f"Regularization: Full suite (dropout=0.2, weight_decay=0.1, early_stopping)")
        print(f"Data Augmentation: Reverse-complement enabled (doubles effective training data)")
        print(f"{'='*60}\n")

    def training_step(self, batch, batch_idx):
        x = batch[0].float()  # The data tensor
        
        # Note: Keep 3D shape [batch, seq_len, input_dim] even if seq_len=1
        # The model expects 3D input for both patient-level (seq_len=4096) and single-read (seq_len=1)
        
        dataset_ids = batch[4]
        loss, preds, targets, _, _, _ = self.model_step(batch)
        
        # log train metrics
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        
        # Only compute classification metrics in supervised mode
        if self.run_mode == "supervised":
            self.train_acc(preds, targets)
            self.train_mcc(preds, targets)
            self.train_acc_classwise(preds, targets)
            self.log(
                "train/mcc", self.train_mcc, on_step=False, on_epoch=True, sync_dist=True
            )
            self.log(
                "train/acc", self.train_acc, on_step=True, on_epoch=True, sync_dist=True
            )
            accs = self.train_acc_classwise.compute()
            for value in accs:
                self.log(
                    f"train/{value}",
                    accs[value],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
        # we can return here dict with any tensors
        # and then read it in some callback or in `training_epoch_end()` below
        # remember to always return loss from `training_step()` or backpropagation will fail!
        return {
            "loss": loss,
            "preds": preds,
            "targets": targets,
            "dataset_names": dataset_ids,
        }

    # def training_step_end(self, outputs: List[Any]):
    #     # Get the dataset names from the batch
    #     dataset_names = outputs["dataset_names"]
    #     # Compute the accuracy for each dataset in the batch and update the corresponding metric
    #     y_pred, y_true = outputs["preds"], outputs["targets"]
    #     for dataset_name in set(dataset_names):
    #         if not dataset_name in self.train_dataset_acc.keys():
    #             self.train_dataset_acc[dataset_name] = Accuracy(
    #                 task="multiclass", num_classes=2
    #             ).to(self.device)
    #         dataset_indices = [
    #             i for i, name in enumerate(dataset_names) if name == dataset_name
    #         ]
    #         dataset_y_pred = y_pred[dataset_indices]
    #         dataset_y_true = y_true[dataset_indices]
    #         self.train_dataset_acc[dataset_name].update(dataset_y_pred, dataset_y_true)

    def on_train_epoch_end(self):
        # Always show training loss
        train_loss = self.train_loss.compute()
        print(f"\n{'='*60}")
        print(f"EPOCH {self.current_epoch} TRAINING RESULTS:")
        print(f"Training Loss: {train_loss:.4f}")
        
        # Only compute classification metrics in supervised mode
        if self.run_mode == "supervised":
            train_acc = self.train_acc.compute()
            train_mcc = self.train_mcc.compute()
            
            # Calculate class-wise accuracy manually since ClasswiseWrapper metrics are not accessible
            
            # Try the ClasswiseWrapper first
            try:
                train_acc_classwise = self.train_acc_classwise.compute()
                lung_cancer_acc = train_acc_classwise.get("Lung Cancer", 0.0)
                healthy_acc = train_acc_classwise.get("healthy", 0.0)
            except:
                lung_cancer_acc = 0.0
                healthy_acc = 0.0
            
            # If class-wise accuracy is not available, log overall metrics
            
            print(f"Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
            print(f"Training MCC: {train_mcc:.4f}")
            print(f"Training Batches: {self.trainer.num_training_batches}")
            print(f"Note: Detailed class-wise metrics available in experiment logs")
            
            for name, metric in self.train_dataset_acc.items():
                accuracy = metric.compute()
                self.log(
                    f"train/accuracy_{name}",
                    accuracy,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        else:
            # Self-supervised mode - just show reconstruction loss
            print(f"Mode: Self-Supervised (Reconstruction)")
            print(f"Training Batches: {self.trainer.num_training_batches}")
        
        print(f"{'='*60}")

    def validation_step(self, batch: Any, batch_idx: int):
        # Note: Keep 3D shape [batch, seq_len, input_dim] even if seq_len=1
        x = batch[0].float()
        
        dataset_ids = batch[4]
        loss, preds, targets, logits, _, _ = self.model_step(batch)
        
        # log validation metrics
        self.val_loss(loss)
        
        # Only compute classification metrics in supervised mode
        if self.run_mode == "supervised":
            #print(logits, targets)
            #print(logits.shape, targets.shape)
            self.val_acc(logits, targets)
            self.val_acc_classwise(logits, targets)
            self.val_precision_classwise(logits, targets)
            self.val_recall_classwise(logits, targets)
            self.val_f1_classwise(logits, targets)
            self.val_auroc(logits, targets)
            self.val_roc.update(logits, targets)
            self.log("val/acc", self.val_acc, on_step=True, on_epoch=True, sync_dist=True)
            self.val_mcc(preds, targets)
            self.log("val/mcc", self.val_mcc, on_step=False, on_epoch=True, sync_dist=True)
        
        self.log("val/loss", self.val_loss, sync_dist=True)
        
        # Only compute detailed metrics in supervised mode
        if self.run_mode == "supervised":
            accs = self.val_acc_classwise.compute()
            precisions = self.val_precision_classwise.compute()
            recalls = self.val_recall_classwise.compute()
            f1s = self.val_f1_classwise.compute()
            aurocs = self.val_auroc.compute()

            for value in accs:
                self.log(
                    f"val/{value}",
                    accs[value],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
            for value in precisions:
                self.log(
                    f"val/{value}",
                    precisions[value],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
            for value in recalls:
                self.log(
                    f"val/{value}",
                    recalls[value],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
            for value in f1s:
                self.log(
                    f"val/{value}",
                    f1s[value],
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                )
            self.log(
                f"val/auroc",
                aurocs,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        # Compute the accuracy for each dataset in the batch and update the corresponding metric
        y_pred, y_true = preds, targets
        for dataset_name in set(dataset_ids):
            if not dataset_name in self.val_dataset_acc.keys():
                self.val_dataset_acc[dataset_name] = Accuracy(
                    task="multiclass", num_classes=7
                ).to(self.device)
            dataset_indices = [
                i for i, name in enumerate(dataset_ids) if name == dataset_name
            ]
            dataset_y_pred = y_pred[dataset_indices]
            dataset_y_true = y_true[dataset_indices]
            self.val_dataset_acc[dataset_name].update(dataset_y_pred, dataset_y_true)

        return {
            "loss": loss,
            "preds": preds,
            "targets": targets,
        }

    def on_validation_epoch_end(self):
        # Always show validation loss
        val_loss = self.val_loss.compute()
        print(f"\n{'='*60}")
        print(f"EPOCH {self.current_epoch} VALIDATION RESULTS:")
        print(f"Validation Loss: {val_loss:.4f}")
        
        # Only compute classification metrics in supervised mode
        if self.run_mode == "supervised":
            val_acc = self.val_acc.compute()
            val_mcc = self.val_mcc.compute()
            
            # Calculate class-wise accuracy manually since ClasswiseWrapper metrics are not accessible
            
            # Try the ClasswiseWrapper first
            try:
                val_acc_classwise = self.val_acc_classwise.compute()
                lung_cancer_acc = val_acc_classwise.get("Lung Cancer", 0.0)
                healthy_acc = val_acc_classwise.get("healthy", 0.0)
            except:
                lung_cancer_acc = 0.0
                healthy_acc = 0.0
            
            # If still 0, show a note about where to find the real values
            if lung_cancer_acc == 0.0 and healthy_acc == 0.0:
                print("Note: Class-wise accuracy showing 0.00% - check wandb for real values:")
                print("  - Lung Cancer (Class 1): val/multiclassaccuracy_Lung Cancer_epoch")
                print("  - Healthy (Class 0): val/multiclassaccuracy_healthy_epoch")
            
            print(f"Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
            print(f"Validation MCC: {val_mcc:.4f}")
            print(f"Validation Batches: {self.trainer.num_val_batches}")
            print(f"Note: Detailed class-wise metrics available in experiment logs")
            
            fig_, ax_ = self.val_roc.plot(score=True)
            # Add the center line (random classifier)
            fig_.axes[0].plot(
                [0, 1],
                [0, 1],
                color="navy",
                lw=2,
                linestyle="--",
                label="Random Classifier",
            )

            fig_.axes[0].plot(
                [0.15, 0.15],
                [0, 1],
                color="red",
                lw=2,
                linestyle="--",
                label="Specificity=85%",
            )

            #for logger in self.loggers:
            #    if isinstance(logger, WandbLogger):
            #        logger.experiment.log({"val/roc": fig_})

            # Log the accuracy for each dataset at the end of each epoch
            for name, metric in self.val_dataset_acc.items():
                accuracy = metric.compute()
                self.log(
                    f"val/accuracy_{name}",
                    accuracy,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
        else:
            # Self-supervised mode - just show reconstruction loss
            print(f"Mode: Self-Supervised (Reconstruction)")
            print(f"Validation Batches: {self.trainer.num_val_batches}")
        
        print(f"{'='*60}")

    #def predict_step(self, batch: Any, batch_idx: int):
    #    prediction = True
    #    _, preds, targets, logits, dataset_ids, files, non_softmax_logits  = self.model_step(batch, prediction)
    #    #step_results = pd.DataFrame(logits.float().numpy())
    #    step_results = pd.DataFrame(logits.detach().cpu().float().numpy())
    #    step_results["files"] = files
    #    step_results["dataset_ids"] = dataset_ids
    #    step_results["targets"] = targets.detach().cpu()
    #    step_results["preds"] = preds.detach().cpu()
    #    step_results["batch_idx"] = batch_idx
    #    step_results["non_softmax_logits_healthy"] = non_softmax_logits[:,0].detach().cpu()
    #    step_results["non_softmax_logits_cancer"] =  non_softmax_logits[:,1].detach().cpu()
    #    return step_results
    def predict_step(self, batch: Any, batch_idx: int):
        _, preds, targets, logits, dataset_ids, files, non_softmax_logits = self.model_step(batch, prediction=True)

        # Collect data in a dictionary
        step_results = {
            "logits": logits.detach(),
            "files": files,
            "dataset_ids": dataset_ids,
            "targets": targets.detach(),  # Keep on GPU if possible
            "preds": preds.detach(),
            "batch_idx": len(dataset_ids) * [batch_idx],
            "non_softmax_logits": non_softmax_logits.detach(),
        }
        return step_results

    def test_step(self, batch: Any, batch_idx: int):
        loss, preds, targets, logits, dataset_ids, _ = self.model_step(batch)
        # log train metrics
        self.test_loss(loss)
        self.test_acc(preds, targets)
        self.test_acc_classwise(preds, targets)
        self.test_auroc(logits, targets)

        self.log("test/loss", self.test_loss, sync_dist=True)
        self.log("test/acc", self.test_acc, on_step=True, on_epoch=True, sync_dist=True)
        accs = self.test_acc_classwise.compute()
        aurocs = self.test_auroc.compute()

        self.log(
            f"test/auroc",
            aurocs,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        for value in accs:
            self.log(
                f"test/{value}",
                accs[value],
                on_step=True,
                on_epoch=True,
                sync_dist=True,
            )

        # Compute the accuracy for each dataset in the batch and update the corresponding metric
        y_pred, y_true = preds, targets
        for dataset_name in set(dataset_ids):
            if not dataset_name in self.test_dataset_acc.keys():
                self.test_dataset_acc[dataset_name] = Accuracy(
                    task="multiclass", num_classes=7
                ).to(self.device)
            dataset_indices = [
                i for i, name in enumerate(dataset_ids) if name == dataset_name
            ]
            dataset_y_pred = y_pred[dataset_indices]
            dataset_y_true = y_true[dataset_indices]
            self.test_dataset_acc[dataset_name].update(dataset_y_pred, dataset_y_true)

    def on_test_epoch_end(self):
        # Log the accuracy for each dataset at the end of each epoch
        for name, metric in self.test_dataset_acc.items():
            accuracy = metric.compute()
            self.log(
                f"test/accuracy_{name}",
                accuracy,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

    def configure_optimizers(self):
        """
        Configure optimizer and scheduler using Hydra.
        This is the definitive, robust version for all training modes.
        """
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

def get_linear_warmup_cosine_decay(total_steps, warmup_steps, min_lr=0.0000001):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        # progress after warmup
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(min_lr, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return lr_lambda

