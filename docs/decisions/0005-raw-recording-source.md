# 0005: A raw-recording data source for model debugging (Loomy stays the evaluation reference)

- **Status:** accepted (owner, 2026-12-18: "Please enable the cassandraloader interface as well (to have recompute without loomy")
- **Scope:** how a model capture can read its input. Adds the `scene` source beside the Loomy source of decision 0001.
- **Changes to the reference:** none (read-only, imported lazily inside the model environment).
- **Numbering:** 0004 is used on another branch, so this record is 0005.

## Context
- Decision 0001: real data enters the workbench only through Loomy and the GT config's data module. That stays right for
  evaluation: Loomy brings labels, the split and the exact preprocessing of training and evaluation.
- Model debugging (W37) needs reruns on raw Cassandra recordings (`.scene` files) that have no Loomy dataset yet: new
  drives, field clips of false AEB activations, recordings with sensors the dataset did not keep.
- The reference already reads such recordings: the sequence runner (`xtorch_usecases/multimodal/scripts/
  sequence_runner_helpers.py`, `sequence_runner_torch.py`) builds a `CassandraSceneDataModule` from
  `xtorch_common/sequence_reader/` and runs the model on it.

## Decision
Add a second, explicitly debug-only source to the capture: `--source scene` (default `loomy`, unchanged).

- It uses the reference's own reader classes (`CassandraSceneDataModule`, `CassandraDataset`) and the sequence
  runner's input configuration, never our own parser of the recording format.
- A run on recordings has **no ground truth**. The manifest says so (`source.data.gt: false`); the backend's summary then
  says `has_gt: false` and returns no TP / FP / FN, precision / recall, calibration precision, FP hypotheses or worst
  frames (only detection counts), the Overview hides those cards, and GT studies are skipped, instead of counting every
  detection as a false positive.
- Everything that needs labels or the Loomy dataset (explain level with matching and DN replays, ground-truth configs,
  split SHA filters, `--data_root`, batching over several captures, `run_parallel` with several captures) is refused
  with a clear message.
- Loomy remains the reference for evaluation. A scene run is for looking at the model and its sensors, and for
  comparing variants on the same recording. Before trusting a scene run's numbers against Loomy runs, one recording
  that exists in both must be run both ways and compared in the Compare tab (open point for the A6000).
- MI-T-01 (debug radar fields) uses the reader's dataset class: a subclass keeps the model's input bit-identical and
  hands the raw fields to the capture as a side channel (never to the model).

## Consequences
- New files: `adapters/capture/gtdebug_capture/scene_source.py`, `commands/18_scene_probe.sh`; `25_eval_capture.sh`
  gets `EVAL_DATA=scene`; Run Control gets Source = Recording (.scene).
- The manifest gets `source.data` (kind, gt, odometry / radar source, scene list with index checksums). Schema is
  additive.
- The live / what-if model server refuses recordings (its head-input cache is keyed by Loomy sequences).
- The reference stays untouched; its imports stay lazy so the workbench still runs on a machine without torch.
- Not verified on a real recording yet: the A6000 checklist is in `features/model_capture.md`.

## Alternatives considered
- Build a Loomy dataset from each recording first: right for evaluation, too slow for quick debugging, and it needs
  the dataset creation pipeline on every new clip.
- Write our own recording reader: rejected, it would drift from the reference (the argument of decision 0001).
