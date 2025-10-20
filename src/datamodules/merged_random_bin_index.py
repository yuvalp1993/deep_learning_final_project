from typing import Optional
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from collections import Counter

from src.datamodules.components.data_random_access import BinaryIndexFilesDataset
from src.datamodules.components.df_loaders import load_df, datasets_per_cancer
import logging

log = logging.getLogger(__name__)


class MergedRandomBinIndexDataModule(LightningDataModule):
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
        per_patient_split: bool = True,
        train_paths_to_index_files: str = "",
        train_paths_to_meta_folder: str = "",
        val_paths_to_index_files: str = "",
        val_paths_to_meta_folder: str = "",
        test_paths_to_index_files: str = "",
        test_paths_to_meta_folder: str = "",
        test_overfitting: bool = False,
        small_portion_sample: bool = True,
        train_divide_fasta_by: int = 2000000,
        val_divide_fasta_by: int = 80000,
        train_fraction: int = 0.8,
        fast_dev_run: bool = False,
        load_shuffled=True,
        loading_format="Nuc",
        single_read_length=150,
        fold_mixing="samples",
        number_of_folds=5,
        current_fold=1,
        cancer_selection=None,
        output_dir="",
        reverse_complement_augmentation=False,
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

    def load_dataset_df(
        self,
        train_or_test_dataset_df,
        index_files_folders: list[str],
        meta_folders: list[str],
        load_shuffled,
        loading_format,
        fold_mixing,
        number_of_folds,
        current_fold,
        cancer_selection,
    ):
        datasets_to_keep = datasets_per_cancer[cancer_selection]
        # concat all the datasets for all selected cancers
        all_datasets = set()
        for col in datasets_to_keep.columns:
            all_datasets.update(datasets_to_keep.loc[0, col])
        all_datasets = list(all_datasets)
        all_datasets.sort()
        
        index_files_folders = [
            item
            for item in index_files_folders
            if Path(item).parent.name[-4:] in all_datasets
        ]
        meta_folders = [
            item
            for item in meta_folders
            if Path(item).parent.name[-4:] in all_datasets
        ]

        # print( index_files_folders, meta_folders, filtered_list_paths, filtered_list_meta )
        if fold_mixing == "datasets":
            # fold_mixing, number_of_folds, current_fold
            # Set your desired number of folds
            k = len(index_files_folders)

            # Set the fold number you want to use
            fold_number = current_fold

            # Define the KFold object with random_state for reproducibility
            kf = KFold(n_splits=k, shuffle=True, random_state=42)

            # Get the indices for the specified fold_number
            fold_indices = list(kf.split(index_files_folders))[fold_number - 1]

            # Separate your DataFrame based on these indices
            train_set_paths = [index_files_folders[i] for i in fold_indices[0].tolist()]
            test_set_paths = [index_files_folders[i] for i in fold_indices[1].tolist()]
            train_set_meta = [meta_folders[i] for i in fold_indices[0].tolist()]
            test_set_meta = [meta_folders[i] for i in fold_indices[1].tolist()]

            if train_or_test_dataset_df == "train_dataset_df":
                index_files_folders = train_set_paths
                meta_folders = train_set_meta
            elif train_or_test_dataset_df == "test_dataset_df":
                index_files_folders = test_set_paths
                meta_folders = test_set_meta
        dataset_df = pd.DataFrame()
        for dataset_index in range(len(index_files_folders)):
            dataset_id = Path(meta_folders[dataset_index]).parent.name[-4:]
            single_df = load_df(
                train_or_test_dataset_df,
                index_files_folders[dataset_index],
                meta_folders[dataset_index],
                load_shuffled,
                loading_format,
                fold_mixing,
                number_of_folds,
                current_fold,
                cancer_selection,
            )
            if single_df is None:
                log.info(
                    f"No samples for dataset: {Path(meta_folders[dataset_index]).parent.name[-4:]} for cancers: {cancer_selection}"
                )
                continue
            single_df["dataset_id"] = dataset_id
            single_df["dataset_path"] = Path(index_files_folders[dataset_index])

            dataset_df = pd.concat([dataset_df, single_df])
        dataset_df.reset_index(inplace=True, drop=True)
        return dataset_df

    def train_val_split(self, dataset, train_fraction=0.8):
        df = dataset.sample(frac=1).reset_index(drop=True)
        n_rows = int(df.shape[0] * train_fraction)
        train_df = df.iloc[:n_rows, :]
        val_df = df.iloc[n_rows:, :]
        val_df.reset_index(inplace=True, drop=True)
        return train_df, val_df

    def setup(self, stage: Optional[str] = None):
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by lightning when doing `trainer.fit()` and `trainer.test()`, so be
        careful not to execute the random split twice! The `stage` can be used to differentiate
        whether it's called before trainer.fit()` or `trainer.test()`.
        """

        if stage == "fit" and not self.data_train and not self.data_val:
            dataset_df = self.load_dataset_df(
                "train_dataset_df",
                self.hparams.train_paths_to_index_files,
                self.hparams.train_paths_to_meta_folder,
                self.hparams.load_shuffled,
                self.hparams.loading_format,
                self.hparams.fold_mixing,
                self.hparams.number_of_folds,
                self.hparams.current_fold,
                self.hparams.cancer_selection,
            )
            dataset_df.to_csv(
                Path(self.hparams["output_dir"])
                / f"fold_{self.hparams.current_fold}_fit.csv"
            )
            if self.hparams.per_patient_split:
                train_df, val_df = self.train_val_split(
                    dataset=dataset_df, train_fraction=self.hparams.train_fraction
                )
            else:
                train_df = dataset_df
                val_df = self.load_dataset_df(
                    "train_dataset_df",
                    self.hparams.val_paths_to_index_files,
                    self.hparams.val_paths_to_meta_folder,
                )
            train_df.to_csv(
                Path(self.hparams["output_dir"])
                / f"fold_{self.hparams.current_fold}_train.csv"
            )
            val_df.to_csv(
                Path(self.hparams["output_dir"])
                / f"fold_{self.hparams.current_fold}_val.csv"
            )
            self.data_train = BinaryIndexFilesDataset(
                df=train_df,
                batch_size_of_sample=self.hparams.batch_size_of_sample,
                divide_fasta_by=self.hparams.train_divide_fasta_by,
                fasta_read_length=self.hparams.single_read_length,
                classification=True,
                small_portion_sample=self.hparams.small_portion_sample,
                fast_dev_run=self.hparams.fast_dev_run,
                load_shuffled=self.hparams.load_shuffled,
                loading_format=self.hparams.loading_format,
                reverse_complement_augmentation=self.hparams.reverse_complement_augmentation,
            )
            self.data_val = BinaryIndexFilesDataset(
                df=val_df,
                batch_size_of_sample=self.hparams.batch_size_of_sample,
                divide_fasta_by=self.hparams.val_divide_fasta_by,
                fasta_read_length=self.hparams.single_read_length,
                classification=True,
                fast_dev_run=self.hparams.fast_dev_run,
                load_shuffled=self.hparams.load_shuffled,
                loading_format=self.hparams.loading_format,
            )
            # print(train_df)
        # Assign test dataset for use in dataloader(s)
        if stage == "test" and not self.data_test:
            test_df = self.load_dataset_df(
                "test_dataset_df",
                self.hparams.test_paths_to_index_files,
                self.hparams.test_paths_to_meta_folder,
                # small_portion_sample=self.hparams.small_portion_sample,
                load_shuffled=self.hparams.load_shuffled,
                loading_format=self.hparams.loading_format,
                fold_mixing=self.hparams.fold_mixing,
                number_of_folds=self.hparams.number_of_folds,
                current_fold=self.hparams.current_fold,
                cancer_selection=self.hparams.cancer_selection,
            )
            test_df.to_csv(
                Path(self.hparams["output_dir"])
                / f"fold_{self.hparams.current_fold}_test.csv"
            )

            
            # CRITICAL: Create file_path column for BinaryIndexFilesDataset
            test_df["file_path"] = test_df.apply(
                lambda row: str(Path(row["dataset_path"]) / row["FILE_NAME"]), axis=1
            )
            
            self.data_test = BinaryIndexFilesDataset(
                df=test_df,
                batch_size_of_sample=self.hparams.batch_size_of_sample,
                divide_fasta_by=self.hparams.val_divide_fasta_by,
                small_portion_sample=False,
                fasta_read_length=self.hparams.single_read_length,
                classification=True,
                fast_dev_run=self.hparams.fast_dev_run,
                load_shuffled=self.hparams.load_shuffled,
                loading_format=self.hparams.loading_format,
            )
            
            log.info(f"Test dataset created with {len(self.data_test)} total samples")

    def set_phase(self, phase: dict):
        if hasattr(self.data_train, "set_dataset_part"):
            self.data_train.set_dataset_part(part=phase.get("file_part"))

    def train_dataloader(self):
        dataset = self.data_train  # type: BinaryIndexFilesDataset

        # 1) Extract the class label for each "batch index" in the dataset
        #    dataset.batches_indexes_data is a Tensor of shape [N_batches, batch_size_of_sample+1],
        #    whose last column is the file_index -> phenotype_index.
        file_indices = dataset.batches_indexes_data[:, -1].tolist()
        # Map file_index -> class index
        labels = [dataset.fasta_data["phenotype_index"].iloc[int(fi)] for fi in file_indices]

        # 2) Compute per-class counts and inverse-frequency weights
        class_counts = Counter(labels)
        # total number of batches = len(labels)
        total = len(labels)
        # weight for class c = total / (num_classes * count[c])
        class_weights = {c: total / (len(class_counts) * cnt) for c, cnt in class_counts.items()}

        # 3) Build a weight for each sample (batch)
        sample_weights = [class_weights[label] for label in labels]

        # 4) Create the sampler
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=total,    # how many draws per epoch
            replacement=True      # sample with replacement
        )

        # 5) Return DataLoader using the sampler (drop shuffle!)
        return DataLoader(
            dataset=dataset,
            batch_size=self.hparams.batch_size,  # your existing batch_size
            sampler=sampler,                     # <-- use sampler instead of shuffle
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            drop_last=True,
        )
        #return DataLoader(
        #    dataset=self.data_train,
        #    batch_size=self.hparams.batch_size,
        #    num_workers=self.hparams.num_workers,
        #    pin_memory=self.hparams.pin_memory,
        #    shuffle=True,
        #    drop_last=True,
        #)

    def val_dataloader(self):
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=True,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=True,
        )


if __name__ == "__main__":
    _ = MergedRandomBinIndexDataModule()
