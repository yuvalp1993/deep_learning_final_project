import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
    dotenv=True,
)

# ------------------------------------------------------------------------------------ #
# `pyrootutils.setup_root(...)` is an optional line at the top of each entry file
# that helps to make the environment more robust and convenient
#
# the main advantages are:
# - allows you to keep all entry files in "src/" without installing project as a package
# - makes paths and scripts always work no matter where is your current work dir
# - automatically loads environment variables from ".env" file if exists
#
# how it works:
# - the line above recursively searches for either ".git" or "pyproject.toml" in present
#   and parent dirs, to determine the project root dir
# - adds root dir to the PYTHONPATH (if `pythonpath=True`), so this file can be run from
#   any place without installing project as a package
# - sets PROJECT_ROOT environment variable which is used in "configs/paths/default.yaml"
#   to make all paths always relative to the project root
# - loads environment variables from ".env" file in root dir (if `dotenv=True`)
#
# you can remove `pyrootutils.setup_root(...)` if you:
# 1. either install project as a package or move each entry file to the project root dir
# 2. simply remove PROJECT_ROOT variable from paths in "configs/paths/default.yaml"
# 3. always run entry files from the project root dir
#
# https://github.com/ashleve/pyrootutils
# ------------------------------------------------------------------------------------ #
from typing import List, Tuple
import pandas as pd
import hydra
from pathlib import Path
from pytorch_lightning import LightningDataModule, LightningModule, Trainer
from pytorch_lightning.loggers import Logger
from omegaconf import DictConfig, OmegaConf
from src import utils
import torch


log = utils.get_pylogger(__name__)


def aggregate_per_file(predictions):
    results = pd.DataFrame()
    for group, group_preds in predictions.groupby("files"):
        logits = group_preds[1].tolist()
        target = group_preds["targets"].iloc[0].item()
        logits_mean = torch.tensor(logits).mean()
        results = pd.concat(
            [
                results,
                pd.DataFrame(
                    [
                        {
                            "file": group,
                            "logits_mean": logits_mean.item(),
                            "target": target,
                            "logits": [logits],
                        }
                    ]
                ),
            ]
        )

    return results


def performance_eval(predictions, output_dir):
    predictions_per_file = aggregate_per_file(predictions)
    predictions_per_file.to_csv(Path(output_dir) / "preds_per_file.csv")
    # evaluate_per_cancer()
    # evaluate_per_dataset()


@utils.task_wrapper
def evaluate(cfg: DictConfig) -> Tuple[dict, dict]:
    """Evaluates given checkpoint on a datamodule testset.
    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.
    Args:
        cfg (DictConfig): Configuration composed by Hydra.
    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    assert cfg.ckpt_path

    # Load the fold of the ckpt run
    #checkpoint_run_config = Path(cfg.ckpt_path).parent.parent / ".hydra" / "config.yaml"
    #if not checkpoint_run_config.exists():
    #    log.warning("No config file in checkpoint, continuing with the default")
    #ckpt_fold = OmegaConf.load(checkpoint_run_config).datamodule.current_fold
    #cfg.datamodule.current_fold = ckpt_fold

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)
    # trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)
    # metric_dict = trainer.callback_metrics
    # return metric_dict, object_dict

    test_predictions_path = Path(cfg.paths.output_dir) / "test_predictions.csv"
    if not test_predictions_path.exists():
        log.info("Starting testing!")
        log.info(f"Test paths: {cfg.datamodule.test_paths_to_index_files}")
        log.info(f"Cancer selection: {cfg.datamodule.cancer_selection}")
        log.info(f"Fold settings: fold_mixing={cfg.datamodule.fold_mixing}, num_folds={cfg.datamodule.number_of_folds}, current_fold={cfg.datamodule.current_fold}")
        log.info(f"CRITICAL: batch_size_of_sample={cfg.datamodule.batch_size_of_sample}")
        log.info(f"CRITICAL: val_divide_fasta_by={cfg.datamodule.val_divide_fasta_by}")
        log.info(f"CRITICAL: small_portion_sample={cfg.datamodule.small_portion_sample}")
        
        datamodule.setup(stage="test")
        
        # Check the CSV that was saved
        csv_path = Path(cfg.paths.output_dir) / f"fold_{cfg.datamodule.current_fold}_test.csv"
        if csv_path.exists():
            import pandas as pd
            test_csv = pd.read_csv(csv_path)
            log.info(f"Test CSV loaded with {len(test_csv)} patients")
            if len(test_csv) > 0:
                log.info(f"Cancer types in test CSV: {test_csv['phenotype'].value_counts().to_dict()}")
        else:
            log.warning(f"Test CSV not found at: {csv_path}")
        
        dataloaders = datamodule.test_dataloader()
        
        # Check if dataloader is empty
        log.info(f"Test dataloader has {len(dataloaders.dataset)} samples")
        if len(dataloaders.dataset) == 0:
            log.error("Test dataloader is empty! Check your datamodule configuration.")
            log.error("This usually means: 1) Test data paths are wrong, 2) Cancer selection doesn't match test data, 3) Fold splitting removed all data")
            raise ValueError("Test dataloader is empty")
        
        test_metadata = dataloaders.dataset.fasta_data
        
        # Load checkpoint weights into model before predicting
        # Don't pass both model and ckpt_path to avoid conflicts
        log.info(f"Loading checkpoint from: {cfg.ckpt_path}")
        checkpoint = torch.load(cfg.ckpt_path)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        
        # for predictions use trainer.predict(...) - pass model only, no ckpt_path
        predictions = trainer.predict(
            model=model, dataloaders=dataloaders
        )
        #predictions = pd.concat(predictions)
        #predictions.reset_index(inplace=True, drop=True)
        #predictions.to_csv(test_predictions_path)
        #### Efficient code:
            # Flatten outputs
        all_results = []
        #print(predictions)
        for batch_outputs in predictions:
            #print("concating predictions")
            all_results.append(batch_outputs)

        # Initialize lists for each field
        logits, files, dataset_ids, targets, preds, batch_idx, non_softmax_logits = [], [], [], [], [], [], []

        for result in all_results:
            #print("datasets", result["dataset_ids"])
            logits.append(result["logits"])
            files.extend(result["files"])
            dataset_ids.extend(result["dataset_ids"])
            targets.append(result["targets"])
            preds.append(result["preds"])
            batch_idx.extend(result["batch_idx"])
            non_softmax_logits.append(result["non_softmax_logits"])

        # Concatenate tensors
        logits = torch.cat(logits)
        targets = torch.cat(targets)
        preds = torch.cat(preds)
        batch_idx = torch.tensor(batch_idx)
        non_softmax_logits = torch.cat(non_softmax_logits)

        # Extract class logits
        non_softmax_logits_healthy = non_softmax_logits[:, 0]
        #non_softmax_logits_cancer = non_softmax_logits[:, 1]
        non_softmax_logits_Breast  = non_softmax_logits[:, 1]
        non_softmax_logits_Colorectal = non_softmax_logits[:, 2]
        non_softmax_logits_Lung = non_softmax_logits[:, 3]
        non_softmax_logits_Ovarian = non_softmax_logits[:, 4]
        non_softmax_logits_Pancreatic = non_softmax_logits[:, 5]
        non_softmax_logits_Renal = non_softmax_logits[:, 6]

        # Move to CPU and convert to numpy
        results_df = pd.DataFrame({
            "0": logits[:, 0].cpu().numpy(),
            "1": logits[:, 1].cpu().numpy(),
            "files": files,
            "dataset_ids": dataset_ids,
            "targets": targets.cpu().numpy(),
            "preds": preds.cpu().numpy(),
            "batch_idx": batch_idx.cpu().numpy(),
            "non_softmax_logits_healthy": non_softmax_logits_healthy.cpu().numpy(),
            #"non_softmax_logits_cancer": non_softmax_logits_cancer.cpu().numpy(),
            "non_softmax_logits_Breast": non_softmax_logits_Breast.cpu().numpy(),
            "non_softmax_logits_Colorectal": non_softmax_logits_Colorectal.cpu().numpy(),
            "non_softmax_logits_Lung": non_softmax_logits_Lung.cpu().numpy(),
            "non_softmax_logits_Ovarian": non_softmax_logits_Ovarian.cpu().numpy(),
            "non_softmax_logits_Pancreatic": non_softmax_logits_Pancreatic.cpu().numpy(),
            "non_softmax_logits_Renal": non_softmax_logits_Renal.cpu().numpy(),
        })
        results_df.reset_index(inplace=True, drop=True)
        results_df.to_csv(test_predictions_path)
        predictions = results_df




    else:
        log.info("Test predictions are available, skipping extraction...")
        predictions = pd.read_csv(test_predictions_path)
    predictions.rename(columns={"files": "FILE_NAME", "1": "prob"}, inplace=True)
    merged_df = predictions.merge(test_metadata, on="FILE_NAME", how="left")
    merged_df["fold"] = cfg.datamodule.current_fold
    merged_df["group"] = "test"
    relevant_columns = [
        "fold",
        "group",
        "dataset_ids",
        "FILE_NAME",
        "phenotype",
        "targets",
        "prob",
        "preds",
        "non_softmax_logits_healthy",
        #"non_softmax_logits_cancer"
        "non_softmax_logits_Breast",
        "non_softmax_logits_Colorectal",
        "non_softmax_logits_Lung",
        "non_softmax_logits_Ovarian",
        "non_softmax_logits_Pancreatic",
        "non_softmax_logits_Renal"
    ]
    merged_df = merged_df[relevant_columns]
    merged_df.to_csv(Path(cfg.paths.output_dir) / "test_results.csv")
    # performance_eval(predictions, output_dir=cfg.paths.output_dir)
    
    # Return empty dicts since this is evaluation, not training
    return {}, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    utils.extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    main()
