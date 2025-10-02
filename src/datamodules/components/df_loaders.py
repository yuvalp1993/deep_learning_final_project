from pathlib import Path
from sklearn.model_selection import KFold
import pandas as pd
from src.datamodules.components.utils import (
    IluminaMetaParser,
    cip_to_idx_ext,
    rename_phenotypes,
)
from src.datamodules.components.split_folds import (
    equalize_cancer_healthy_nums,
    extract_fold,
)
import logging


log = logging.getLogger(__name__)

# 0602 - dataset of responders
# "Breast Cancer":      4 datasets 3601, 5339, 6132, 0001,0602 with datasets fold_mixing current fold: 1-4
# "Colorectal Cancer":  3 datasets 3601, 5339, 6132            with datasets fold_mixing current fold: 1-3
# "Lung Cancer":        4 datasets 3601, 5339, 6132, 6237      with datasets fold_mixing current fold: 1-4
# "Ovarian Cancer":     4 datasets 3601, 5339, 6132, 4939      with datasets fold_mixing current fold: 1-4
# "Pancreatic Cancer":  2 datasets 5339, 6132                  with datasets fold_mixing current fold: 1-2
# "Renal Cancer":       1 dataset 6132                         with datasets fold_mixing current fold: 1

datasets_per_cancer = pd.DataFrame(
    [
        {
            "Breast Cancer": ["3601", "5339", "6132", "0001","0602","0003"],
            "Colorectal Cancer": ["3601", "5339", "6132"],
            "Lung Cancer": ["3601", "5339", "6132", "6237", "0099"],
            "Ovarian Cancer": ["3601", "5339", "6132", "4939"],
            "Pancreatic Cancer": [
                "5339", "6132", "0002"
            ],  # not enough samples for 5-fold: "6132" has only 4
            "Renal Cancer": ["6132"],
            "Healthy": ["3601", "5339", "6132", "6237", "0001", "0002","0602", "0099"],
        }
    ]
)


def load_6132(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    unwanted_files = [
        "SLX-12841.D703_D508.HFNWFBBXX.s_8.GRCh37.bwa.bam.cip",
        "SLX-13227.D701_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D701_D504.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D702_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D702_D504.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D703_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D704_D506.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D704_D508.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D705_D506.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D701_D508.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D702_D507.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D704_D505.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D705_D504.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D706_D503.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D707_D502.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D708_D508.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
    ]

    phenotype_rename_map = {
        "healthy": "Healthy",
        "breast": "Breast Cancer",
        "colorectal": "Colorectal Cancer",
        "lung": "Lung Cancer",
        "ovarian": "Ovarian Cancer",
        "pancreatic": "Pancreatic Cancer",
        "renal": "Renal Cancer",
    }

    def subject_id_fixer(df):
        df = df[~df.subject_id.str.contains("_T")]
        df.loc[~df.subject_id.str.contains("HIP|batch"), "subject_id"] = df.loc[
            ~df.subject_id.str.contains("HIP"), "subject_id"
        ].apply(lambda s: s + "_1")
        return df

    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                #{"r_1.fq.gz.cip": "bam_shuffled.idx"}, regex=True
                {"r_1.fq.gz.cip": "5Mil.bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace(
                #{"r_1.fq.gz.cip": "bam.idx"}, regex=True
                {"r_1.fq.gz.cip": "5Mil.bam.idx"}, regex=True
            )

        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        unwanted_files=unwanted_files,
        subjects_transforms=[
            subject_id_fixer,
            lambda df: df[df.phenotype.isin(phenotype_rename_map.keys())],
        ],
        filenames_transforms=[
            file_rename,
            # lambda df: df[df.FILE_NAME.str.contains("bam_shuffled.idx")],
            lambda df: df[df.FILE_NAME.str.contains(".idx")],
        ],
        transforms=[
            rename_phenotypes(phenotype_rename_map),
            lambda df: df[df.phenotype.isin(cancer_selection)],
            equalize_cancer_healthy_nums(),
        ],
        #'Ovarian Cancer'])]],
        remove_missing_files=True,
    )
    return parser.data


def load_3601(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                {"bam.cip": "realigned.bam.notAlignedToGenes_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace(
                {"bam.cip": "realigned.bam.notAlignedToGenes.idx"}, regex=True
            )
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    unwanted_samples = ["EGAN00001567775", "EGAN00001567742", "EGAN00001567740"] + [
        "EGAN00001567621",
        "EGAN00001567622",
    ]  # Bad bam + short reads

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        merge_on_lib_name=True,
        transforms=[
            lambda df: df[df.subject_id.str.endswith("P")],
            lambda df: df[df.phenotype.isin(cancer_selection)],
            lambda df: df[~df.EA_SAMPLE_ID.isin(unwanted_samples)],
            equalize_cancer_healthy_nums(),
        ],
        filenames_transforms=[file_rename],
    )
    return parser.data


def load_5339(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def subject_id_fixer(df):
        df.subject_id = df.subject_id.apply(
            lambda s: s.split("_")[0]
            if "Day" not in s
            else s.split("_")[0] + "_D" + s.split(" ")[-1]
        )
        df.subject_id = df.subject_id.apply(lambda s: s.split("_")[0])
        return df

    days_to_keep = [
        "CGPLLU13_Pre-treatment, Day -2",
        "CGPLLU14_Pre-treatment, Day -38",
        "CGPLLU244_Pre-treatment, Day -7",
        "CGPLLU245_Pre-treatment, Day -32",
        "CGPLLU246_Pre-treatment, Day -21",
        "CGPLLU264_Pre-treatment, Day -1",
        "CGPLLU265_Pre-treatment, Day 0",
        "CGPLLU266_Pre-treatment, Day 0",
        "CGPLLU267_Pre-treatment, Day -1",
        "CGPLLU269_Pre-treatment, Day 0",
        "CGPLLU271_Pre-treatment, Day 0",
        "CGPLLU43_Pre-treatment, Day -1",
        "CGPLLU86_Pre-treatment, Day 0",
        "CGPLLU88_Pre-treatment, Day 0",
        "CGPLLU89_Pre-treatment, Day 0",
    ]

    def file_rename(df):
        # df.FILE_NAME = df.FILE_NAME.replace({"r_1.fq.gz.cip": "GRCh37.bwa.bam.idx"}, regex=True)
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace({".cip": "_shuffled.idx"}, regex=True)
        else:
            df.FILE_NAME = df.FILE_NAME.replace({".cip": ".idx"}, regex=True)
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        subjects_transforms=[
            lambda df: df[
                (df.subject_id.isin(days_to_keep))
                | ~df.subject_id.str.contains("Day|Post|Lymphocyte")
            ],
            subject_id_fixer,
        ],
        filenames_transforms=[file_rename],
        transforms=[
            lambda df: df[df.phenotype.isin(cancer_selection)],
            equalize_cancer_healthy_nums(),
        ],
        remove_missing_files=True,
    )
    return parser.data


def load_6237(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def alias_fixer(df):
        df.loc[:, "SAMPLE_ALIAS"] = df.loc[:, "SAMPLE_ALIAS"].apply(
            lambda s: s.split("_")[0]
        )
        return df

    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME.replace(
                {".bam.cip": ".bam_shuffled.idx"}, regex=True, inplace=True
            )
        else:
            df.FILE_NAME.replace({".bam.cip": ".bam.idx"}, regex=True, inplace=True)
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    phenotype_rename_map = {"LUAD": "Lung Cancer", "Control": "Healthy"}

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        subjects_transforms=[lambda df: df[df.organism_part == "Plasma"]],
        filenames_transforms=[
            # cip_to_idx_ext,
            # lambda df: df[df.phenotype.isin(["Healthy", "Breast Cancer"])],
            lambda df: df[df.SAMPLE_ALIAS.str.contains("Pre|Control")],
            alias_fixer,
            file_rename,
        ],
        transforms=[
            rename_phenotypes(phenotype_rename_map),
            lambda df: df[df.phenotype.isin(cancer_selection)],
            equalize_cancer_healthy_nums(),
        ],
    )

    return parser.data


def load_4939(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def alias_to_subject(df):
        df.subject_id = df.alias_2
        df = df.drop("alias_2", axis=1)
        return df

    def subject_fixer(df):
        df.loc[:, "SAMPLE_ALIAS"] = df.SAMPLE_ALIAS.apply(
            lambda s: "_".join(s.split("_")[:-1])
        )
        return df

    def file_rename(df):
        # df.FILE_NAME = df.FILE_NAME.replace({"r_1.fq.gz.cip": "GRCh37.bwa.bam.idx"}, regex=True)
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                {"r_1.fq.gz.cip": "bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace(
                {"r_1.fq.gz.cip": "bam.idx"}, regex=True
            )
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        subjects_transforms=[
            alias_to_subject,
            lambda df: df[~df.subject_id.str.contains("IVSS|post")],
            lambda df: df[~df.subject_id.isin(["X75_2_preT"])],
            # Remove X75_2 because of X75_1 (not sure what those mean)
        ],
        filenames_transforms=[
            file_rename,
            # lambda df: df[df.FILE_NAME.str.contains("GRCh37.bwa.bam.idx")],
            # lambda df: df[df.FILE_NAME.str.contains("bam_shuffled.idx")],
            lambda df: df[df.FILE_NAME.str.contains(".idx")],
            subject_fixer,
        ],
        transforms=[
            rename_phenotypes({"HGSOC": "Ovarian Cancer"}),
            lambda df: df[df.phenotype.isin(cancer_selection)],
            equalize_cancer_healthy_nums(),
        ],
    )
    return parser.data


def load_0001(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                {"bam.cip": "bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace({"bam.cip": "bam.idx"}, regex=True)
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        merge_on_lib_name=False,
        transforms=[
            lambda df: df[df.phenotype.isin(cancer_selection)],
            equalize_cancer_healthy_nums(),
        ],
        filenames_transforms=[file_rename],
    )
    return parser.data


def load_0602(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                {".bam.cip": ".5Mil.bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace({".bam.cip": ".5Mil.bam.idx"}, regex=True)
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    phenotype_rename_map = {"NA": "Lung Cancer", "Non_Responder": "Breast Cancer", "Responder": "Healthy"}
    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        merge_on_lib_name=False,
        transforms=[
            rename_phenotypes(phenotype_rename_map),
            lambda df: df[df.phenotype.isin(cancer_selection)],
        ],
        filenames_transforms=[file_rename],
    )
    return parser.data

def load_0003(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                {".bam.cip": ".5Mil.bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace({".bam.cip": ".5Mil.bam.idx"}, regex=True)
        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    phenotype_rename_map = {"NA": "Lung Cancer", "Non_Responder": "Breast Cancer", "Responder": "Healthy"}
    parser = IluminaMetaParser(
        meta_folder=meta_folder_path,
        data_path=data_path,
        merge_on_lib_name=False,
        transforms=[
            rename_phenotypes(phenotype_rename_map),
            #lambda df: df[df.phenotype.isin(cancer_selection)],
        ],
        filenames_transforms=[file_rename],
    )
    return parser.data


def load_0002(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    meta_folder_path = Path(meta_folder_path)  # Convert to Path object at function start
    unwanted_files = [
        "SLX-12841.D703_D508.HFNWFBBXX.s_8.GRCh37.bwa.bam.cip",
        "SLX-13227.D701_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D701_D504.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D702_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D702_D504.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D703_D502.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D704_D506.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D704_D508.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13227.D705_D506.CBMJTANXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D701_D508.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D702_D507.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D704_D505.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D705_D504.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D706_D503.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D707_D502.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
        "SLX-13710.D708_D508.HNVLTAFXX.s_1.GRCh37.bwa.bam.cip",
    ]

    phenotype_rename_map = {
        "NonCancer": "Healthy",
        "NoHealthy": "Healthy",
    }

    def subject_id_fixer(df):
        df = df[~df.subject_id.str.contains("_T")]
        df.loc[~df.subject_id.str.contains("HIP|batch"), "subject_id"] = df.loc[
            ~df.subject_id.str.contains("HIP"), "subject_id"
        ].apply(lambda s: s + "_1")
        return df

    def file_rename(df):
        if load_shuffled:
            df.FILE_NAME = df.FILE_NAME.replace(
                #{"r_1.fq.gz.cip": "bam_shuffled.idx"}, regex=True
                {"r_1.fq.gz.cip": "5Mil.bam_shuffled.idx"}, regex=True
            )
        else:
            df.FILE_NAME = df.FILE_NAME.replace(
                #{"r_1.fq.gz.cip": "bam.idx"}, regex=True
                {"r_1.fq.gz.cip": "5Mil.bam.idx"}, regex=True
            )

        if loading_format == "annotations":
            df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
        return df

    def load_meta():
        meta_file = meta_folder_path / "Run_Sample_meta_info.map"
        sample_file = meta_folder_path / "Sample_File.map"
        df = pd.read_csv(
            meta_file,
            sep="\t",
            names=[
                "subject_id",
                "gender",
                "phenotype",
                "ENA-CHECKLIST",
            ],
        )
        df = df[~df.subject_id.isin(unwanted_files)]
        df = df[df.phenotype.isin(cancer_selection)]
        df = subject_id_fixer(df)
        df = rename_phenotypes(phenotype_rename_map)(df)
        df = df[df.phenotype.isin(cancer_selection)]
        return df

    def load_sample():
        sample_file = meta_folder_path / "Sample_File.map"
        df = pd.read_csv(
            sample_file,
            sep="\t",
            names=[
                "subject_id",
                "sample_id",
                "FILE_NAME",
                "file_id",
            ],
        )
        return df

    def merge_meta_sample():
        meta_df = load_meta()
        sample_df = load_sample()
        df = pd.merge(meta_df, sample_df, on="subject_id", how="inner")
        df = df[df.phenotype.isin(cancer_selection)]
        df["dataset_path"] = data_path
        df = file_rename(df)
        return df

    return merge_meta_sample()


def load_00099(
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    cancer_selection,
):
    """Simple loader for dataset 0099 - just parse the complex metadata format"""
    
    # Read and parse the complex metadata
    meta_file = Path(meta_folder_path) / "Run_Sample_meta_info.map"
    phenotypes = {}
    
    with open(meta_file, 'r') as f:
        for line in f:
            if 'phenotype=' in line:
                parts = line.strip().split(';')
                subject_id = None
                phenotype = None
                for part in parts:
                    if part.startswith('subject_id='):
                        subject_id = part.split('=')[1]
                    elif part.startswith('phenotype='):
                        phenotype = part.split('=')[1]
                if subject_id and phenotype:
                    phenotypes[subject_id] = phenotype
    
    # Create simple DataFrame with just what we need
    df = pd.DataFrame([
        {'subject_id': k, 'phenotype': v, 'FILE_NAME': f"{k}.bam.cip"}
        for k, v in phenotypes.items()
    ])
    
    # Filter by cancer selection and add dataset path
    df = df[df.phenotype.isin(cancer_selection)]
    df['dataset_path'] = Path(data_path)
    
    # Apply file renaming
    if load_shuffled:
        df.FILE_NAME = df.FILE_NAME.replace({".bam.cip": ".bam_shuffled.idx"}, regex=True)
    else:
        df.FILE_NAME = df.FILE_NAME.replace({".bam.cip": ".bam.idx"}, regex=True)
    
    if loading_format == "annotations":
        df.FILE_NAME = df.FILE_NAME.replace({"bam": "bam_annotations"}, regex=True)
    
    return df


def load_df(
    dataset_part,
    data_path,
    meta_folder_path,
    load_shuffled,
    loading_format,
    fold_mixing,
    number_of_folds,
    current_fold,
    cancer_selection,
):
    data_path = Path(data_path)
    meta_folder_path = Path(meta_folder_path)
    sample = data_path.parent.name
    dataset_name = sample[-4:]
    data_classes = cancer_selection.copy()
    data_classes.append("Healthy")
    wanted_classes = list()
    # Filter the classes that exist in the dataset
    for data_class in data_classes:
        if dataset_name in datasets_per_cancer[data_class].iloc[0]:
            wanted_classes.append(data_class)
    # # If there are no more than one class in the dataset, skipping
    # if len(wanted_classes) < 2:
    #     return
    if dataset_name == "3601":
        data = load_3601(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "6237":
        data = load_6237(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "4939":
        data = load_4939(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "6132":
        data = load_6132(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "5339":
        data = load_5339(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "0001":
        data = load_0001(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "0602":
        data = load_0602(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "0003":
        data = load_0003(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "0002":
        data = load_0002(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    elif dataset_name == "0099":
        data = load_00099(
            str(data_path),
            str(meta_folder_path),
            load_shuffled,
            loading_format,
            wanted_classes,
        )
    if fold_mixing == "samples":
        data = extract_fold(
            data,
            dataset_part=dataset_part,
            fold=current_fold,
            num_of_folds=number_of_folds,
        )
    return data
