"""A small evaluator on the real Lightning, built like the project's (xtorch/inference): a module with backends that are no torch modules, a metrics
container, a saver callback. Used by test_profile_run.py. Options: the file for the predictions, then ``compiled`` / ``spawn`` / ``short`` / ``long`` / ``crash``."""

import os
import sys
import time

import pytorch_lightning as pl  # pyrefly: ignore[missing-import]
import torch
from pytorch_lightning.profilers import PassThroughProfiler, SimpleProfiler  # pyrefly: ignore[missing-import]

FLAGS = sys.argv[2:]
PROFILERS = {"": lambda: None, "empty": PassThroughProfiler, "own": SimpleProfiler}  # what the config of the project gives the Trainer: SMALL_PROFILER


class Frames(torch.utils.data.Dataset):
    def __len__(self):
        return 12 if "short" in FLAGS else 200 if "long" in FLAGS else 40

    def __getitem__(self, i):
        time.sleep(0.004)
        return torch.full((4, 8), float(i))


class Slow(torch.nn.Module):
    def forward(self, x):
        time.sleep(0.03)
        return x * 2


class Compiled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inside = torch.nn.Linear(8, 8)
        self.run = torch.compile(lambda x: self.inside(x), backend="eager") if "compiled" in FLAGS else self.inside

    def forward(self, x):
        return self.run(x)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.head = torch.nn.Sequential(torch.nn.Linear(8, 8), Slow()), Compiled()
        self.unused = torch.nn.Linear(2, 2)

    def forward(self, x):
        return self.head(self.encoder(x))


class Backend:
    def __init__(self, model):
        self._model = model

    def __call__(self, x):
        return self._model(x)


class Metrics:
    def update(self, _name, _pred):
        time.sleep(0.01)


class Module(pl.LightningModule):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self._backends, self._metrics = [Backend(Model())], Metrics()

    def predict_step(self, batch, batch_idx):
        if "crash" in FLAGS:
            raise RuntimeError("no memory for this")
        pred = self._backends[0](batch)
        self._metrics.update("torch", pred)
        return pred


class BBox3DPredictionAndGroundtruthSaver(pl.Callback):
    def __init__(self):
        self.all = []

    @property
    def state_key(self):
        return self._generate_state_key(folder="/secret/folder")

    def on_predict_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        time.sleep(0.005)
        self.all.append(outputs.sum().item())

    def on_predict_epoch_end(self, trainer, module):
        with open(sys.argv[1], "w", encoding="utf-8") as fh:
            fh.write("\n".join(map(repr, self.all)))


if __name__ == "__main__":
    kw = {"num_workers": 2, "multiprocessing_context": "spawn"} if "spawn" in FLAGS else {}
    pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False, profiler=PROFILERS[os.environ.get("SMALL_PROFILER", "")](),
               callbacks=[BBox3DPredictionAndGroundtruthSaver()]).predict(Module(), torch.utils.data.DataLoader(Frames(), batch_size=None, **kw), return_predictions=False)
