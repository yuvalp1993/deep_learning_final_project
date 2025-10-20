import pandas as pd
from sklearn.model_selection import KFold
import logging

log = logging.getLogger(__name__)


def equalize_cancer_healthy_nums():
    def f(df):
        df = df.sort_values(by="FILE_NAME")
        # Calculate the number of Healthy samples
        healthy_count = df[df["phenotype"] == "Healthy"].shape[0]

        # Calculate the number of samples for non-healthy
        cancer_count = df[df["phenotype"] != "Healthy"].shape[0]

        # Determine the minimum count among the groups
        min_count = min(healthy_count, cancer_count)

        # Keep only min_count rows where phenotype contains 'Healthy'
        # healthy_rows = df.loc[df["phenotype"] == "Healthy"]
        healthy_rows = df.loc[df["phenotype"] == "Healthy"][
            :min_count
        ]  # .sample(min_count) # TODO: take only the first ones

        # All rows where phenotype does not contain 'Healthy'
        other_rows = df.loc[~df["phenotype"].isin(["Healthy"])]

        # Concatenate the two subsamples
        df = pd.concat([healthy_rows, other_rows]).reset_index(drop=True)

        return df

    return f


def extract_fold(data, dataset_part, fold, num_of_folds):
    # sort by file name to keep deterministic results for groupby
    data = data.sort_values(by="FILE_NAME")
    # fold_mixing, number_of_folds, current_fold
    # Set your desired number of folds
    k = num_of_folds
    
    # Special case: if num_of_folds=1, return ALL data (no splitting)
    # This is used for evaluation on full test set
    if k == 1:
        log.info("No fold splitting (num_of_folds=1), returning all data")
        return data

    # Set the fold number you want to use
    fold_number = fold
    data_df = pd.DataFrame()
    for phenotype, phenotype_df in data.groupby("phenotype"):
        log.info(phenotype)
        if phenotype_df.shape[0] < k:
            if phenotype_df.shape[0] < fold_number:
                break
            k = phenotype_df.shape[0]
        # Define the KFold object with random_state for reproducibility
        kf = KFold(n_splits=k, shuffle=True, random_state=42)
        # Get the indices for the specified fold_number
        fold_indices = list(kf.split(phenotype_df))[fold_number - 1]

        # Separate your DataFrame based on these indices
        train_set = phenotype_df.iloc[fold_indices[0]]
        test_set = phenotype_df.iloc[fold_indices[1]]

        if dataset_part == "train_dataset_df":
            group_df = train_set
        elif dataset_part == "test_dataset_df":
            group_df = test_set
        data_df = pd.concat([data_df, group_df])
    return data_df
