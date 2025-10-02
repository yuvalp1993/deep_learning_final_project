import mmap
import random
import struct
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from src.datamodules.components.utils import decode, encode


class BinaryIndexFilesDataset(Dataset):
    def __init__(
        self,
        index_files_folder,
        file_names,
        labels,
        batch_size_of_sample,
        temp_batch_db_prefix,
        divide_fasta_by=1,
        fasta_read_length=10,
        transform=None,
        classification=False,
        testing=False,
        binary_seq_length=101,
    ):
        """
        Args:
            fastaListFile (string): Path to the txt file containing a list of fasta files.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.binary_seq_length = binary_seq_length
        self.testing = testing
        self.classification = classification
        self.batch_size_of_sample = batch_size_of_sample
        self.divide_fasta_by = divide_fasta_by
        self.fasta_read_length = fasta_read_length
        self.fasta_filename_list = file_names
        if "aligned_to_genes" in index_files_folder:
            self.fasta_filename_list = self.fasta_filename_list.str.replace("bam", "realigned.bam")
        self.fasta_class_list = labels
        self.fasta_read_number_list = []
        self.fasta_sample_list_len = 0
        self.word2idx = {"A": 0, "T": 1, "G": 2, "C": 3, "N": 4}
        self.root_dir = Path(index_files_folder)
        self.transform = transform
        self.read_groups_list = []
        self.batches_indexes_data = []
        self.struct_format = ">1B1H1L"
        self.read_size = len(
            encode([int(x) for x in "1" * self.fasta_read_length], 2)
        ) + struct.calcsize(self.struct_format)
        self.len_encoded_nuc_seq = len(encode([int(x) for x in "1" * self.fasta_read_length], 2))
        self.part = 0

        self.label_to_class = {
            #"Healthy": 0,
            #"Breast Cancer": 1,
            #"Colorectal Cancer": 2,
            #"Lung Cancer": 3,
            #"Ovarian Cancer": 4,
            "Healthy": 0,
            "Breast Cancer": 1,
            "Colorectal Cancer": 2,
            "Lung Cancer": 3,
            "Ovarian Cancer": 4,
            "Pancreatic Cancer": 5,
            "Renal Cancer": 6,
        }
        self.aligned = "aligned_to_genes" in str(self.root_dir)
        self.suffix = ".idx" if not self.aligned else ".notAlignedToGenes.idx"
        self.samples_to_class = {}
        self.locations = list(
            range(0, self.batch_size_of_sample * self.read_size, self.read_size)
        )  # can be moved outside
        for i, fasta_file in enumerate(self.fasta_filename_list):
            print(fasta_file)
            binary_file_path = self.root_dir / f"{str(fasta_file[0:-4])}{self.suffix}"
            with open(binary_file_path, "rb") as binary_file:
                binary_file_mm = mmap.mmap(binary_file.fileno(), 0, flags=mmap.PROT_WRITE)
                print(int(binary_file_mm.size() / self.binary_seq_length))  # ?
                print(int(binary_file_mm.size() / self.read_size))  # how many sequences?
                if int(binary_file_mm.size() // self.binary_seq_length) != int(
                    binary_file_mm.size() / self.binary_seq_length
                ):
                    raise ValueError(
                        "The index file didnt divide evenly by the size of reads "
                        "(maybe the size of reads in file and specified in parameters different). For File: ",
                    )
                self.fasta_read_number_list.append(
                    int(binary_file_path.stat().st_size / self.read_size)
                    - self.batch_size_of_sample
                )
                self.samples_to_class[fasta_file] = self.label_to_class[
                    self.fasta_class_list.iloc[i]
                ]
        # RUNNING DATASET TESTS
        self.id_sample_list = []
        self.create_and_shuffle_fasta_sample_list(initiation=True)

    def __len__(self):
        return int(self.fasta_sample_list_len)

    def __getitem__(self, idx):
        # Gets the file index and location to read the batch from
        first_id, file_index = self.batches_indexes_data[idx]
        # print(self.batches_indexes_data[idx])
        fasta_file_name = str(self.fasta_filename_list.iloc[file_index])[0:-4] + self.suffix
        fasta_file_path = self.root_dir / fasta_file_name
        assert fasta_file_path.exists()
        with open(fasta_file_path, "rb") as binary_file_new:
            binary_file_new.seek(
                first_id
                + np.random.randint(low=0, high=self.batch_size_of_sample) * self.read_size
            )
            binary_data = binary_file_new.read(self.batch_size_of_sample * self.read_size)
        metadata_list = []
        fasta_read_sequences = np.empty(
            (len(self.locations), self.fasta_read_length), dtype=np.long
        )
        for i, loc in enumerate(self.locations):
            fasta_read_sequences[i] = decode(
                binary_data[loc : loc + self.len_encoded_nuc_seq], 2, self.fasta_read_length
            )
            metadata_list.append(
                struct.unpack(
                    ">1B1H1L", binary_data[loc + self.len_encoded_nuc_seq : loc + self.read_size]
                )
            )
        if self.classification:
            target_classes_sequences = np.empty([1], dtype="int")
            target_classes_sequences[0] = self.label_to_class[
                self.fasta_class_list.iloc[file_index]
            ]
            target_sample_id_sequences = np.empty([1], dtype="int")
            target_sample_id_sequences[0] = file_index
            return (
                fasta_read_sequences[:, :-1],
                target_classes_sequences,
                target_sample_id_sequences,
                np.array(metadata_list),
            )
        return fasta_read_sequences[:, :-3], fasta_read_sequences[:, 3:]

    def create_and_shuffle_fasta_sample_list(self, initiation=True):
        self.fasta_sample_list_len = 0
        self.batches_indexes_data = []
        for i, fasta_file_name in enumerate(self.fasta_filename_list):
            if initiation:
                print(
                    "loading fasta file: ", str(fasta_file_name[0:-4]) + ".notAlignedToGenes.idx"
                )
            new_line_number = min(self.divide_fasta_by, self.fasta_read_number_list[i])
            # Gets the amount of lines that divides evenly by the batch size
            num_of_valid_lines = int(
                (new_line_number // self.batch_size_of_sample) * self.batch_size_of_sample
            )
            total_line_list = range(0, self.fasta_read_number_list[i], self.batch_size_of_sample)
            sampled_line_list = random.sample(
                total_line_list, k=num_of_valid_lines // self.batch_size_of_sample
            )
            temp_samples_list = [(j, i) for j in sampled_line_list]
            self.id_sample_list = self.id_sample_list + temp_samples_list
            self.batches_indexes_data += temp_samples_list
            if initiation:
                print("loaded ", num_of_valid_lines, " lines")
                print("loaded ", len(temp_samples_list), " batches")
            # Updates amount of reads
            self.fasta_sample_list_len += len(temp_samples_list)
        print("done")
