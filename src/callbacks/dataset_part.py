import pytorch_lightning as pl


class DatasetPartCallback(pl.Callback):
    def _prepare_epoch(self, trainer, model, epoch):
        phase = {"file_part": epoch}
        trainer.datamodule.set_phase(phase)

    def on_train_epoch_end(self, trainer, model):
        print("epoch end callback")
        self._prepare_epoch(trainer, model, trainer.current_epoch + 1)
