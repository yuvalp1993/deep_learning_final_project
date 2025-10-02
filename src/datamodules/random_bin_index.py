from typing import Optional

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.datamodules.components.data_random_access import BinaryIndexFilesDataset
from src.datamodules.components.df_loaders import load_df


class RandomBinIndexDataModule(LightningDataModule):
    """LightningDataModule for BinaryIndexFilesDataset dataset.

    A DataModule implements 5 key methods:
        - prepare_data (things to do on 1 GPU/TPU, not on every GPU/TPU in distributed mode)
        - setup (things to do on every accelerator in distributed mode)
        - train_dataloader (the training dataloader)
        - val_dataloader (the validation dataloader(s))
        - test_dataloader (the test dataloader(s))

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://pytorch-lightning.readthedocs.io/en/latest/extensions/datamodules.html
    """

    def __init__(
        self,
        batch_size: int = 64,
        batch_size_of_sample: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        path_to_index_files_train: str = "",
        path_to_meta_folder_train: str = "",
        path_to_index_files_val: str = "",
        path_to_meta_folder_val: str = "",
        path_to_index_files_test: str = "",
        path_to_meta_folder_test: str = "",
        fast_dev_run: bool = False,
        test_overfitting: bool = False,
    ):
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def prepare_data(self):
        """Download data if needed.

        This method is called only from a single GPU.
        Do not use it to assign state (self.x = y).
        """
        pass

    def setup(self, stage: Optional[str] = None):
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning when doing `trainer.fit()` and `trainer.test()`, so be
        careful not to execute the random split twice! The `stage` can be used to differentiate
        whether it's called before trainer.fit()` or `trainer.test()`.
        """
        if not self.data_train and not self.data_val and not self.data_test:
            train_df = load_df(self.hparams.path_to_index_files_train, self.hparams.path_to_meta_folder_train)
            val_df = load_df(self.hparams.path_to_index_files_val, self.hparams.path_to_meta_folder_val)
            small_portion_sample = True
            # if self.hparams.test_overfitting:
            #     small_portion_sample = False
            #     files_per_class = 1
            #     train_df_cancer = train_df[train_df["phenotype"] == "Breast Cancer"]
            #     train_df_healthy = train_df[train_df["phenotype"] == "Healthy"]
            #     train_df = train_df_cancer[:files_per_class].append(
            #         train_df_healthy[:files_per_class], ignore_index=True
            #     )
            #     val_df_cancer = val_df[val_df["phenotype"] == "Breast Cancer"]
            #     val_df_healthy = val_df[val_df["phenotype"] == "Healthy"]
            #     val_df = val_df_cancer[:files_per_class].append(
            #         val_df_healthy[:files_per_class], ignore_index=True
            #     )

            # test_df = load_df(self.hparams.path_to_index_files_test)
            self.data_train = BinaryIndexFilesDataset(
                index_files_folders=self.hparams.path_to_index_files_train,
                file_names=train_df.FILE_NAME,
                labels=train_df.phenotype,
                temp_batch_db_prefix="train",
                batch_size_of_sample=self.hparams.batch_size_of_sample,
                divide_fasta_by=2000000,
                fasta_read_length=100,
                transform=None,
                classification=True,
                binary_seq_length=101,
                small_portion_sample=small_portion_sample,
                testing=self.hparams.fast_dev_run,
                test_overfitting=self.hparams.test_overfitting,
            )

            self.data_val = BinaryIndexFilesDataset(
                index_files_folders=self.hparams.path_to_index_files_val,
                file_names=val_df.FILE_NAME,
                labels=val_df.phenotype,
                temp_batch_db_prefix="train",
                batch_size_of_sample=self.hparams.batch_size_of_sample,
                divide_fasta_by=80000,
                fasta_read_length=100,
                transform=None,
                classification=True,
                binary_seq_length=101,
                testing=self.hparams.fast_dev_run,
            )

    def set_phase(self, phase: dict):
        if hasattr(self.data_train, "set_dataset_part"):
            self.data_train.set_dataset_part(part=phase.get("file_part"))

    def train_dataloader(self):
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=True,
        )
