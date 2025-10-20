import logging
import random
import struct
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datamodules.components.utils import chunks, decode, encode, phenotype


from src import utils

log = utils.get_pylogger(__name__)


def reverse_complement_sequence(sequence):
    """
    Convert nucleotide sequence to reverse complement.
    Encoded values: 0=clipped, 1=A, 2=T, 3=G, 4=C, 5=N, 6=padding
    """
    # Create reverse complement mapping
    complement_map = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3, 5: 5, 6: 6}  # A↔T, G↔C, others unchanged
    
    # Apply complement mapping
    complemented = np.array([complement_map.get(x, x) for x in sequence])
    
    # Reverse the sequence
    reversed_complement = complemented[::-1]
    
    return reversed_complement


class BinaryIndexFilesDataset(Dataset):
    def __init__(
        self,
        df,
        batch_size_of_sample,
        divide_fasta_by=1,
        fasta_read_length=150,
        classification=False,
        small_portion_sample=True,
        change_portion_every_nth_epoch=2,
        fast_dev_run=False,
        unshuffled_loading=True,
        load_shuffled=True,
        loading_format="Nuc",
        reverse_complement_augmentation=False,
    ):
        log.info("Loading dataset")
        if fast_dev_run:
            df = df[:2]
            df.reset_index(inplace=True)
        self.unshuffled_loading = unshuffled_loading
        self.fasta_data = df
        self.classification = classification
        self.batch_size_of_sample = batch_size_of_sample
        self.divide_fasta_by = divide_fasta_by
        self.fasta_read_length = fasta_read_length

        # the reads oriented so that the first read is the first one on the genome and the second is aligned afterwards on the genome
        # the structure of the reads in "nuc" index files:
        # encoded nucleotide sequence of both reads (150+150) with values 0:clipped 1/2/3/4/5 : A/T/G/C/N 6-padding
        # encoded qualities sequence of both reads with values 1-40 1-padding
        # metadata struct of read 1: chromosome index 1-25 0-not mapped , SAM/BAM flag of the read, position of the read on the chromosome
        # metadata struct of read 2: chromosome index 1-25 0-not mapped , SAM/BAM flag of the read, position of the read on the chromosome
        self.struct_format = ">1B1H1L"
        self.struct_format_annotations = ">41d"
        self.read_size = (
            len(encode([int(x) for x in "1" * (self.fasta_read_length * 2)], 3))
            + len(encode([int(x) for x in "1" * (self.fasta_read_length * 2)], 6))
            + struct.calcsize(self.struct_format)
            + struct.calcsize(self.struct_format)
        )

        self.read_annotation_struct_size = struct.calcsize(
            self.struct_format_annotations
        )
        self.read_annotation_164_size = len(encode([int(x) for x in "1" * (164)], 4))
        self.read_annotation_30_size = len(encode([int(x) for x in "1" * (30)], 1))
        self.read_annotation_size = (
            struct.calcsize(self.struct_format_annotations)
            + len(encode([int(x) for x in "1" * (164)], 4))
            + len(encode([int(x) for x in "1" * (30)], 1))
        )

        self.len_encoded_nuc_seq = len(
            encode([int(x) for x in "1" * (self.fasta_read_length * 2)], 3)
        )
        self.len_encoded_qual_seq = len(
            encode([int(x) for x in "1" * (self.fasta_read_length * 2)], 6)
        )
        self.epoch_num = 0
        self.small_portion_sample = small_portion_sample
        self.change_portion_every_nth_epoch = change_portion_every_nth_epoch
        self.num_of_portions = 13
        self.load_shuffled = load_shuffled
        self.loading_format = loading_format
        self.reverse_complement_augmentation = reverse_complement_augmentation
        self.aligned = False
        self.suffix = ".idx" if not self.aligned else ".notAlignedToGenes.idx"
        self.fasta_data["phenotype_index"] = self.fasta_data["phenotype"].apply(
            lambda x: phenotype[x]
        )
        self.fasta_data["file_path"] = (
            self.fasta_data["dataset_path"] / self.fasta_data["FILE_NAME"]
        )
        self.fasta_data["num_of_reads"] = self.fasta_data["file_path"].apply(
            lambda file: self.extract_num_of_reads(file)
        )
        self.fasta_data["row_index"] = self.fasta_data.index
        self.fasta_read_number_list = self.fasta_data["num_of_reads"].to_list()
        log.info(self.fasta_data)
        self.batches_indexes_data = None
        self.batches_indexes_data = self.fasta_data.apply(
            lambda x: self.create_batch(x.row_index, x.FILE_NAME, x.num_of_reads),
            axis=1,
        ).to_list()
        self.batches_indexes_data = torch.cat(self.batches_indexes_data)
        self.samples_to_class = {}
        # for i, fasta_file in enumerate(self.fasta_filename_list):
        #     self.samples_to_class[fasta_file]  = self.fasta_data["phenotype_index"][i]
        # print("for dataset in: ", str(self.root_dirs))
        # print("Total number of reads: ", str(int(self.batches_indexes_data.shape[0])))
        # print("Number of samples per class: ", str(Counter(self.samples_to_class.values())))

    def extract_num_of_reads(self, file):
        binary_file_path = file
        
        # Check if file exists
        if not Path(binary_file_path).exists():
            return 0
            
        binary_file_size = Path(binary_file_path).stat().st_size
        # Updates reads amount in file
        divide_factor = self.num_of_portions if self.small_portion_sample else 1
        # returns num of available reads in the file, and 0 if it is empty
        if (
            self.loading_format == "Nuc"
            or self.loading_format == "Nuc+Qual"
            or self.loading_format == "Qual"
        ):
            total_reads_in_file = int(binary_file_size / (self.read_size * divide_factor))
            num_of_available_batch_reads = total_reads_in_file - self.batch_size_of_sample
        elif self.loading_format == "annotations":
            total_reads_in_file = int(binary_file_size / (self.read_annotation_size * divide_factor))
            num_of_available_batch_reads = total_reads_in_file - self.batch_size_of_sample
        
        # Debug first few files
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0
        if self._debug_count < 3:
            self._debug_count += 1
        
        if num_of_available_batch_reads < 0:
            return 0
        return num_of_available_batch_reads

    def create_batch(self, index, file_name, num_of_reads):
        if self.batches_indexes_data == None:
            log.info(f"loading fasta file: {file_name}")
        new_line_number = min(self.divide_fasta_by, num_of_reads) 
        # Gets the amount of lines that divides evenly by the batch size
        num_of_valid_lines = int(
            (new_line_number // self.batch_size_of_sample) * self.batch_size_of_sample
        )
        #print("number of lines: ", min(self.divide_fasta_by, num_of_reads), num_of_reads, self.divide_fasta_by, num_of_valid_lines)
        if num_of_valid_lines == num_of_reads:
            if num_of_reads > 0:
                num_of_valid_lines = num_of_valid_lines-1
        #temp_samples_list = random.sample(range(1, num_of_reads), k=num_of_valid_lines)
        temp_samples_list = random.sample(range(0, num_of_valid_lines), k=num_of_valid_lines)
        temp_samples_list = list(
            chunks(temp_samples_list, self.batch_size_of_sample, index)
        )
        temp_samples_list = torch.Tensor(temp_samples_list).to(torch.int32)
        return temp_samples_list

    def set_dataset_part(self, part):
        if not self.small_portion_sample:
            return
        log.info(
            f"setting dataset part: {(part // self.change_portion_every_nth_epoch) % self.num_of_portions}"
        )
        self.epoch_num = part
        self.batches_indexes_data = self.fasta_data.apply(
            lambda x: self.create_batch(x.row_index, x.FILE_NAME, x.num_of_reads),
            axis=1,
        ).to_list()
        self.batches_indexes_data = torch.cat(self.batches_indexes_data)

    def __len__(self):
        return int(self.batches_indexes_data.shape[0])

    def __getitem__(self, idx):
        # Gets the file index and location to read the batch from
        fasta_raw_sample = self.batches_indexes_data[idx]
        file_index = int(fasta_raw_sample[-1])
        sequence = fasta_raw_sample[:-1]
        fasta_file_path = self.fasta_data["file_path"][file_index]
        with open(fasta_file_path, "rb") as binary_file:
            # binary_file.seek(self.read_size * 100)
            # opened_line = binary_file.read(self.read_size)
            # print("\n\n\n ------------example nucleotide: ", decode(opened_line[0 : self.len_encoded_nuc_seq], 3, self.fasta_read_length*2), self.fasta_read_length)
            metadata_list = []
            readstrs_binary = []
            qual_list = []
            annotaions_list = []
            sorted_sequence = torch.sort(sequence)
            portion_offset = 0
            if self.small_portion_sample:
                portion_number = (
                    self.epoch_num // self.change_portion_every_nth_epoch
                ) % self.num_of_portions
                try:
                    if (
                        self.loading_format == "Nuc"
                        or self.loading_format == "Nuc+Qual"
                        or self.loading_format == "Qual"
                    ):
                        portion_offset = (
                            self.fasta_read_number_list[file_index]
                            * (portion_number)
                            * self.read_size
                        )
                    elif self.loading_format == "annotations":
                        portion_offset = (
                            self.fasta_read_number_list[file_index]
                            * (portion_number)
                            * self.read_annotation_size
                        )
                except:
                    log.error(
                        f"file index: {file_index}, but list: {len(self.fasta_read_number_list)} length"
                    )
                    raise Exception
            ## Start of reading and decoding nucleotides and qualities or annotations
            if not self.load_shuffled:
                if (
                    self.loading_format == "Nuc"
                    or self.loading_format == "Nuc+Qual"
                    or self.loading_format == "Qual"
                ):
                    locations = list(
                        range(
                            0,
                            self.batch_size_of_sample * self.read_size,
                            self.read_size,
                        )
                    )
                    binary_file.seek(
                        portion_offset + self.read_size * int(sequence[0]), 0
                    )
                    binary_data = binary_file.read(
                        self.batch_size_of_sample * self.read_size
                    )
                elif self.loading_format == "annotations":
                    locations = list(
                        range(
                            0,
                            self.batch_size_of_sample * self.read_annotation_size,
                            self.read_annotation_size,
                        )
                    )
                    binary_file.seek(
                        portion_offset + self.read_annotation_size * int(sequence[0]), 0
                    )
                    binary_data = binary_file.read(
                        self.batch_size_of_sample * self.read_annotation_size
                    )

                for loc in locations:
                    if (
                        self.loading_format == "Nuc"
                        or self.loading_format == "Nuc+Qual"
                        or self.loading_format == "Qual"
                    ):
                        readstrs_binary.append(
                            decode(
                                binary_data[loc : loc + self.len_encoded_nuc_seq],
                                3,
                                self.fasta_read_length * 2,
                            )
                        )
                        qual_list.append(
                            decode(
                                binary_data[
                                    loc
                                    + self.len_encoded_nuc_seq : loc
                                    + self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq
                                ],
                                6,
                                self.fasta_read_length * 2,
                            )
                        )
                        metadata_list.append(
                            struct.unpack(
                                self.struct_format,
                                binary_data[
                                    loc
                                    + self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq : loc
                                    + self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq
                                    + struct.calcsize(self.struct_format)
                                ]
                                # self.struct_format, opened_line[self.len_encoded_nuc_seq : self.read_size]
                            )
                        )
                    if self.loading_format == "annotations":
                        annotaions_list.append(
                            np.concatenate(
                                (
                                    np.array(
                                        struct.unpack(
                                            self.struct_format_annotations,
                                            binary_data[
                                                loc : loc
                                                + self.read_annotation_struct_size
                                            ],
                                        ),
                                        dtype=float,
                                    ),
                                    np.array(
                                        decode(
                                            binary_data[
                                                loc
                                                + self.read_annotation_struct_size : loc
                                                + self.read_annotation_struct_size
                                                + self.read_annotation_164_size
                                            ],
                                            4,
                                            164,
                                        ),
                                        dtype=float,
                                    ),
                                    np.array(
                                        decode(
                                            binary_data[
                                                loc
                                                + self.read_annotation_struct_size
                                                + self.read_annotation_164_size : loc
                                                + self.read_annotation_struct_size
                                                + self.read_annotation_164_size
                                                + self.read_annotation_30_size
                                            ],
                                            1,
                                            30,
                                        ),
                                        dtype=float,
                                    ),
                                ),
                                axis=0,
                            )
                        )
                if (
                    self.loading_format == "Nuc"
                    or self.loading_format == "Nuc+Qual"
                    or self.loading_format == "Qual"
                ):
                    fasta_read_qualities = np.array(qual_list)
                    fasta_read_sequences = np.array(readstrs_binary)
                    metadata_list = metadata_list
                if self.loading_format == "annotations":
                    fasta_read_annotations = np.array(annotaions_list)
            else:
                for line_index, v in enumerate(sorted_sequence.values):
                    if (
                        self.loading_format == "Nuc"
                        or self.loading_format == "Nuc+Qual"
                        or self.loading_format == "Qual"
                    ):
                        if line_index == 0:
                            binary_file.seek(
                                portion_offset + self.read_size * int(v), 0
                            )
                        else:
                            binary_file.seek(
                                int(v - sorted_sequence.values[line_index - 1])
                                * self.read_size
                                - self.read_size,
                                1,
                            )
                        opened_line = binary_file.read(self.read_size)
                        readstrs_binary.append(
                            decode(
                                opened_line[0 : self.len_encoded_nuc_seq],
                                3,
                                self.fasta_read_length * 2,
                            )
                        )
                        qual_list.append(
                            decode(
                                opened_line[
                                    self.len_encoded_nuc_seq : self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq
                                ],
                                6,
                                self.fasta_read_length * 2,
                            )
                        )
                        metadata_list.append(
                            struct.unpack(
                                self.struct_format,
                                opened_line[
                                    self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq : self.len_encoded_nuc_seq
                                    + self.len_encoded_qual_seq
                                    + struct.calcsize(self.struct_format)
                                ]
                                # self.struct_format, opened_line[self.len_encoded_nuc_seq : self.read_size]
                            )
                        )
                    if self.loading_format == "annotations":
                        if line_index == 0:
                            binary_file.seek(
                                portion_offset + self.read_annotation_size * int(v), 0
                            )
                        else:
                            binary_file.seek(
                                int(v - sorted_sequence.values[line_index - 1])
                                * self.read_annotation_size
                                - self.read_annotation_size,
                                1,
                            )
                        opened_line = binary_file.read(self.read_annotation_size)
                        try:
                            annotaions_list.append(
                                np.concatenate(
                                    (
                                        np.array(
                                            struct.unpack(
                                                self.struct_format_annotations,
                                                opened_line[
                                                    0 : self.read_annotation_struct_size
                                                ],
                                            ),
                                            dtype=float,
                                        ),
                                        np.array(
                                            decode(
                                                opened_line[
                                                    self.read_annotation_struct_size : self.read_annotation_struct_size
                                                    + self.read_annotation_164_size
                                                ],
                                                4,
                                                164,
                                            ),
                                            dtype=float,
                                        ),
                                        np.array(
                                            decode(
                                                opened_line[
                                                    self.read_annotation_struct_size
                                                    + self.read_annotation_164_size : self.read_annotation_struct_size
                                                    + self.read_annotation_164_size
                                                    + self.read_annotation_30_size
                                                ],
                                                1,
                                                30,
                                            ),
                                            dtype=float,
                                        ),
                                    ),
                                    axis=0,
                                )
                            )
                        except:
                            log.info(
                                fasta_file_path,
                                "prob line",
                                opened_line,
                                "prob index",
                                line_index,
                            )
                if (
                    self.loading_format == "Nuc"
                    or self.loading_format == "Nuc+Qual"
                    or self.loading_format == "Qual"
                ):
                    orig_order_qual = [
                        i[0]
                        for i in sorted(
                            list(zip(qual_list, sorted_sequence.indices)),
                            key=lambda tup: int(tup[1]),
                        )
                    ]
                    orig_order_binary = [
                        i[0]
                        for i in sorted(
                            list(zip(readstrs_binary, sorted_sequence.indices)),
                            key=lambda tup: int(tup[1]),
                        )
                    ]
                    orig_order_metadata = [
                        i[0]
                        for i in sorted(
                            list(zip(metadata_list, sorted_sequence.indices)),
                            key=lambda tup: int(tup[1]),
                        )
                    ]
                    fasta_read_qualities = np.array(orig_order_qual)
                    fasta_read_sequences = np.array(orig_order_binary)
                    metadata_list = orig_order_metadata
                if self.loading_format == "annotations":
                    orig_order_annotations = [
                        i[0]
                        for i in sorted(
                            list(zip(annotaions_list, sorted_sequence.indices)),
                            key=lambda tup: int(tup[1]),
                        )
                    ]
                    fasta_read_annotations = np.array(orig_order_annotations)
                ## End of reading and decoding nucleotides

        if self.classification:
            target_classes_sequences = np.empty([1], dtype="int")
            target_classes_sequences[0] = self.fasta_data["phenotype_index"][file_index]
            target_sample_id_sequences = np.empty([1], dtype="int")
            target_sample_id_sequences[0] = file_index

            # print(
            #    "\n readseq ", fasta_read_sequences[:, :],
            #    "\n portion ", portion_offset, portion_number,
            #    "\n readseq 0 ", fasta_read_sequences[0, :],
            #    "\n readseq 1 ", fasta_read_sequences[-1, :],
            #    "\n target_class ", target_classes_sequences,
            #    "\n target_sample ", target_sample_id_sequences,
            #    "\n metadata ", np.array(metadata_list),
            #    "\n metadata 0", np.array(metadata_list[0]),
            #    "\n metadata -1", np.array(metadata_list[-1]),
            #    "\n file_index ", self.fasta_data['file_path'][file_index],
            #    "\n file_index ", self.fasta_data['dataset_id'][file_index]
            # )
            if self.loading_format == "Nuc":
                # Apply reverse-complement augmentation if enabled
                if self.reverse_complement_augmentation and random.random() < 0.5:
                    # Apply reverse complement to each sequence in the batch
                    augmented_sequences = np.array([
                        reverse_complement_sequence(seq) for seq in fasta_read_sequences
                    ])
                    return (
                        augmented_sequences[:, :],
                        target_classes_sequences,
                        target_sample_id_sequences,
                        np.array(metadata_list),
                        self.fasta_data["dataset_id"][file_index],
                        self.fasta_data["FILE_NAME"][file_index],
                    )
                else:
                    return (
                        fasta_read_sequences[:, :],
                        target_classes_sequences,
                        target_sample_id_sequences,
                        np.array(metadata_list),
                        self.fasta_data["dataset_id"][file_index],
                        self.fasta_data["FILE_NAME"][file_index],
                    )
            elif self.loading_format == "Qual":
                return (
                    fasta_read_qualities[:, :],
                    target_classes_sequences,
                    target_sample_id_sequences,
                    np.array(metadata_list),
                    self.fasta_data["dataset_id"][file_index],
                    self.fasta_data["FILE_NAME"][file_index],
                )
            elif self.loading_format == "Nuc+Qual":
                return (
                    np.concatenate(
                        (fasta_read_sequences, fasta_read_qualities), axis=1
                    ),
                    target_classes_sequences,
                    target_sample_id_sequences,
                    np.array(metadata_list),
                    self.fasta_data["dataset_id"][file_index],
                    self.fasta_data["FILE_NAME"][file_index],
                )
            elif self.loading_format == "annotations":
                return (
                    fasta_read_annotations,
                    target_classes_sequences,
                    target_sample_id_sequences,
                    np.empty(
                        [1], dtype="int"
                    ),  # placeholder, because no metadata in the annotations file
                    self.fasta_data["dataset_id"][file_index],
                    self.fasta_data["FILE_NAME"][file_index],
                )
        return fasta_read_sequences[:, :-3], fasta_read_sequences[:, 3:]
