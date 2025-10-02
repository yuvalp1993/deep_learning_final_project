import codecs
import gc
import os
import re
import warnings
from enum import Enum

import numpy as np
import pandas as pd


def chunks(samples_list, n, fasta_number):
    # For item i in a range that is a length of l,
    for i in range(0, len(samples_list), n):
        # Create an index range for l of n items:
        tmp = samples_list[i : i + n]
        tmp.append(fasta_number)
        yield tuple(tmp)


def encode(nums, bits):
    # how many bytes?
    quo, rem = divmod(len(nums) * bits, 8)
    # round up to a full byte
    if rem > 0:
        quo += 1
    # for hex encoding
    nbytes = quo * 2
    form = "%%0%dx" % nbytes
    r = 0
    for num in nums:
        r <<= bits
        r |= num
    # encode long int as hex, left-filled with zeros
    rhex = form % r
    return bytes.fromhex(rhex)


def decode(s, bits, n):
    val = int(codecs.encode(s, "hex"), 16)
    # r = []
    r_np = np.empty(n, dtype=np.longlong)
    mask = (1 << bits) - 1
    for i in range(n):
        r_np[n - 1 - i] = val & mask
        # r.append (val & mask)
        val >>= bits
    # r.reverse()
    return r_np


def shuffle_file_data(root_dir, file_name, read_size):
    """Shuffles the file and saves it to root_dir/tmp under the same name."""

    if "aligned_to_genes" in root_dir:
        f_data = open(
            os.path.join(root_dir, file_name[0:-4] + ".notAlignedToGenes.idx"), "rb"
        ).read()
    else:
        f_data = open(os.path.join(root_dir, file_name[0:-4] + ".idx"), "rb").read()
    # Splits the binary data into reads than shuffles them
    shuffled_data = np.fromiter(
        (f_data[i : i + read_size] for i in range(0, len(f_data), read_size)),
        dtype=f"S{read_size}",
        count=len(f_data) // read_size,
    )
    np.random.shuffle(shuffled_data)
    shuffled_data = shuffled_data.tobytes()
    assert len(f_data) == len(shuffled_data)

    print(
        "SAVING SHUFFLED",
        os.path.join(root_dir, "tmp", file_name[0:-4] + ".notAlignedToGenes.idx"),
    )

    if "aligned_to_genes" in root_dir:
        open(
            os.path.join(root_dir, "tmp", file_name[0:-4] + ".notAlignedToGenes.idx"), "wb"
        ).write(shuffled_data)
    else:
        open(os.path.join(root_dir, "tmp", file_name[0:-4] + ".idx"), "wb").write(shuffled_data)
    del shuffled_data
    gc.collect()


NUM_TEST_SAMPLES = "num_test_samples"
metadata_dict = {
    "Breast Cancer": {NUM_TEST_SAMPLES: 6},
    "Colorectal Cancer": {NUM_TEST_SAMPLES: 6},
    "Healthy": {NUM_TEST_SAMPLES: 6},
    "Lung Cancer": {NUM_TEST_SAMPLES: 10},
    "Ovarian Cancer": {NUM_TEST_SAMPLES: 6},
}

# Defines

COLS_REGEX = r"(?<=^).+?(?==)|(?<=%s).+?(?==)"
SUBJECTS_FILENAME = "Run_Sample_meta_info.map"

SAMPLES_FILENAME = "Study_Experiment_Run_sample.map"
SAMPLES_COLS = [
    "STUDY_EGA_ID",
    "STUDY_TITLE",
    "STUDY_TYPE",
    "INSTRUMENT_PLATFORM",
    "INSTRUMENT_MODEL",
    "LIBRARY_LAYOUT",
    "LIBRARY_NAME",
    "LIBRARY_STRATEGY",
    "LIBRARY_SOURCE",
    "LIBRARY_SELECTION",
    "EXPERIMENT_EGA_ID",
    "RUN_EGA_ID",
    "SUBMISSION_CENTER_NAME",
    "RUN_CENTER_NAME",
    "EA_SAMPLE_ID",
    "SAMPLE_ALIAS",
    "BIOSAMPLE_ID",
    "EGA_SAMPLE_ID",
]

FILES_MAPPING_FILENAME = "Sample_File.map"
FILES_MAPPING_COLS = ["SAMPLE_ALIAS", "SAMPLE_ACCESSION", "FILE_NAME", "FILE_ACCESSION"]

FINAL_COLS = ["subject_id", "phenotype", "FILE_NAME", "EA_SAMPLE_ID", "train_or_test"]


# General filter funcs


def cip_to_idx_ext(df):
    df.FILE_NAME = df.FILE_NAME.apply(lambda s: s.replace(".cip", ".idx"))
    return df


def rename_phenotypes(rename_dict):
    def f(df):
        df.phenotype.replace(rename_dict, regex=True, inplace=True)
        return df

    return f


class IluminaMetaParser:
    def __init__(
        self,
        meta_folder,
        invalid_sample_ids=None,
        unwanted_files=None,
        data_path=None,
        phenotype_rename_dict=None,
        test_percent=0.15,
        val_percent=0.15,
        merge_on_lib_name=False,
        transforms=None,
        subjects_transforms=None,
        filenames_transforms=None,
        remove_missing_files=True,
    ):
        """
        @param meta_folder: path to folder containing study .map meta files
        @param invalid_sample_ids: sample id's to exclude
        @param filename_ext_replace: dict mapping, allows file name extension changes
        @param unwanted_files: list containing exact filenames to exclude (before ext replace)
        @param data_path: path to raw data folder. If given, a validation will be made to make sure all files exist, raises exception otherwise.
        @param phenotype_rename_dict: dict mapping, allows renaming of phenotypes.
        """
        self._subjects_df = self._read_subjects_file(
            os.path.join(meta_folder, SUBJECTS_FILENAME), invalid_sample_ids, subjects_transforms
        )
        self._samples_df = self._read_samples_file(os.path.join(meta_folder, SAMPLES_FILENAME))
        self._filenames_df = self._read_file_mappings_file(
            os.path.join(meta_folder, FILES_MAPPING_FILENAME), unwanted_files, filenames_transforms
        )
        self._unwanted_files = unwanted_files
        self._data = None
        self._data_path = data_path
        self._phenotype_rename = phenotype_rename_dict
        self._val_percent = val_percent
        self._test_percent = test_percent
        self._merge_on_lib_name = merge_on_lib_name
        self._transforms = transforms
        self._remove_missing_files = remove_missing_files

    @property
    def data(self):
        if self._data is None:
            if self._merge_on_lib_name:
                self._data = pd.merge(
                    self._subjects_df,
                    self._samples_df,
                    left_on="subject_id",
                    right_on="LIBRARY_NAME",
                )
                self._data = pd.merge(
                    self._data,
                    self._filenames_df,
                    left_on="EA_SAMPLE_ID",
                    right_on="SAMPLE_ACCESSION",
                )
            else:
                self._data = pd.merge(
                    self._subjects_df,
                    self._filenames_df,
                    left_on="subject_id",
                    right_on="SAMPLE_ALIAS",
                )
                self._data = pd.merge(
                    self._data,
                    self._samples_df,
                    left_on="SAMPLE_ACCESSION",
                    right_on="EA_SAMPLE_ID",
                )
            self._data = self._data.drop_duplicates(subset="subject_id", keep="last")
            if self._unwanted_files:
                self._data = self._data[~self._data.FILE_NAME.isin(self._unwanted_files)]
            if self._phenotype_rename:
                self._data = self._data.phenotype.replace(self._phenotype_rename, regex=True)
            self._data = self._data.reindex(columns=FINAL_COLS)
            if self._transforms:
                self._data = self._transform(self._data, self._transforms)
            self.validate_files()
            self._data.reset_index(drop=True, inplace=True)
            self.__train_test_split()
            print("---------\n\n\n\n-------- THE TABLE:", self._data)
        return self._data[FINAL_COLS]

    @staticmethod
    def _transform(data, transforms):
        for transform in transforms:
            data = transform(data)
        return data

    def __train_test_split(self):
        #  Must be called after (or during) data property method
        for phenotype in self.phenotypes:
            val_set_ids = (
                self._data[self._data.phenotype == phenotype]
                .sample(frac=self._val_percent, random_state=1)
                .subject_id
            )
            test_set_ids = (
                self._data[
                    (self._data.phenotype == phenotype)
                    & (~self._data.subject_id.isin(val_set_ids))
                ]
                .sample(frac=self._test_percent, random_state=1)
                .subject_id
            )

            self._data.loc[
                (self._data.phenotype == phenotype) & self._data.subject_id.isin(val_set_ids),
                "train_or_test",
            ] = "val"
            self._data.loc[
                (self._data.phenotype == phenotype) & self._data.subject_id.isin(test_set_ids),
                "train_or_test",
            ] = "test"
            self._data.loc[self._data.train_or_test.isna(), "train_or_test"] = "train"

    def validate_files(self):
        if self._data_path:
            exist = self._data.FILE_NAME.apply(
                lambda f: os.path.isfile(os.path.join(self._data_path, f))
            )
            for file_name in self._data.FILE_NAME[~exist]:
                # warnings.warn(f"File not found {file_name}")
                warnings.warn(f"File not found {self._data_path} {file_name}")
            if self._remove_missing_files:
                self._data = self._data[exist]

    @property
    def phenotypes(self):
        return self.data.phenotype.unique()

    @staticmethod
    def _get_file_columns(path, sep=";"):
        with open(path) as f:
            line = f.readline()
        return re.findall(COLS_REGEX % sep, line)

    @staticmethod
    def _read_subjects_file(path, invalid_sample_ids, transforms):
        cols = IluminaMetaParser._get_file_columns(path)
        df = pd.read_csv(path, sep=";", names=cols, index_col=False)
        df = df.apply(lambda x: x.str[len(x.name + "=") :])
        # ignore_failures=True)  # Remove header that appears on each row
        if transforms:
            df = IluminaMetaParser._transform(df, transforms)
        df = df.drop_duplicates()
        if invalid_sample_ids:
            df = df[~df.subject_id.isin(invalid_sample_ids)]

        return df

    @staticmethod
    def _read_samples_file(path):
        df = pd.read_csv(path, sep="\t", names=SAMPLES_COLS, index_col=False)
        return df

    @staticmethod
    def _read_file_mappings_file(path, unwanted_files, transforms):
        df = pd.read_csv(path, sep="\t", names=FILES_MAPPING_COLS, index_col=False)
        if transforms:
            df = IluminaMetaParser._transform(df, transforms)
        if unwanted_files:
            df = df[~df.FILE_NAME.isin(unwanted_files)]
        return df


phenotype = {
    "Healthy": 0,
    "Breast Cancer": 1,
    "Colorectal Cancer": 2,
    "Lung Cancer": 3,
    "Ovarian Cancer": 4,
    "Pancreatic Cancer": 5,
    "Renal Cancer": 6,
}
