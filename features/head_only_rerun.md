# Head-only re-run (W28) 🟢 built 2026-12-04 · first run on the A6000 pending

## What it answers
"What would this run look like with fewer queries / without radar / without ego-motion compensation / with another
top-k?" for a **whole evaluation**, in minutes instead of a full recompute. The full model runs once (encoders, data
reading, camera decoding); after that only the fusion head and the box decoder run again, as often as you like.

Three levels, cheapest first (owner review `studies/head/head_only_recompute/review.md`, section 4):

| Level | What runs | Use for |
|---|---|---|
| Re-evaluate | nothing: the workbench re-scores the saved detections | score threshold, matching distance, classes, ignore handling (URL / Settings) |
| **Head-only re-run** | fusion head + decoder on the saved head inputs | fewer queries, fewer or no tracked queries, drop / scale a sensor, ego-motion variants, Δt, top-k, attention blocks |
| Full run | everything | encoder, data, config, anything before the fusion head |

The What-if tab is the interactive, one-window version of the same replay (model server, `26_live_server.sh`).

## How to use (Run Control)
1. **Evaluate a checkpoint** with **Save head inputs** ticked (`EVAL_HEAD_INPUTS=1`). The run gets a folder
   `head_inputs/` next to its frames (several MB per frame; pick the sequences you need).
2. **Head-only re-run** (`commands/27_head_replay.sh`): choose that run, then a change:
   - `none`: the **parity check**. It must reproduce the full run; the log and the run's notes say
     "parity: …" with the largest score and position difference. Run it once per model before trusting a variant.
   - `fewer_queries` + "Learned queries kept": the first N learned queries stay, the rest are switched off
     (masked out of self-attention and removed from the output).
   - `drop_camera` / `drop_lidar` / `drop_radar`: that sensor group's features scaled to 0 in cross-attention.
     `drop_radar` zeroes the sampled **radar features only**; the 32 radar query positions are chosen before the head
     inputs are saved and stay (labelled "radar queries kept" in the form).
   - `radar_off` (offered only for runs with radar query slots in `manifest.model.slot_groups`; on a GT/lidar run the
     radar BEV map exists but there are no radar queries, so use `drop_radar`, which there removes the whole radar
     path): `drop_radar` **plus** the radar query slots switched off (`disable_slots` group `radar`, keep 0):
     the radar path is out **approximately**: the switched-off radar slots still exist in the tensors, cross-attend camera
     features, whereas the reference's dropped-radar path decodes 256 queries and has no radar slots at
     all, so the result is not the reference's radar-dropout run (see "radar_off is approximate" below). Report both side by side when attributing a false positive to radar vs camera
     (docs/model_improvement/05_study_protocol.md).
   - Presets of a sensor the run does not have are not offered: Run Control asks `GET /api/x/launcher/replay_presets`
     for the chosen run (from its manifest feature maps), greys out e.g. `drop_lidar` on a 1v5r run, and Start refuses
     it; the command line refuses it before the model is built (`head_replay.preset_problem`).
   - `ego_off`, `ego_no_yaw`, `ego_no_translation`: the relative ego motion used to move the memory is replaced on
     every frame (identity / without rotation / without translation). The model was trained with compensation:
     this measures how much it relies on it.
   - `no_memory`: every frame starts with an empty memory, as the first frame of a recording does. (Until 2027-01-02 only the content
     was emptied and the queries still started where the objects had been. What-if *Clear memory* still does that.)
   - `fewer_tracked` + "Queries kept": only the N best queries are carried to the next frame.
   - All of these in one go, with a table: **Is the tracking worth it?** ([guide](head_choices.md)).
   - **More changes**: any What-if interventions as JSON, e.g. `[{"op":"top_k","value":100}]`,
     `[{"op":"scale_input","target":"lidar","scale":0.5}]`, `[{"op":"dt_override","hz":15}]`.
3. The result is a new run `<full run>__hr_<time>`: open it in **Compare** with the full run as run B.

Terminal: `HR_FROM_RUN=<run> HR_PRESET=fewer_queries HR_KEEP_QUERIES=300 sh commands/27_head_replay.sh`.

## radar_off is approximate

The reference's dropped-radar path (1v5r, radar absent) builds 256 queries and has no radar slots. The replay keeps the
tensor layout of the full run (32 radar | 256 learned | 192 memory): `radar_off` disables the 32 radar slots, but they were
initialised before the head inputs were saved, and still exist as slots. They are not carried to the next frame.
Read `radar_off` as "radar-initialised queries masked", not as a reproduction of the model without radar.

## How it works
- **Saving** (`adapters/capture/gtdebug_capture/head_inputs.py`): a forward pre-hook on `_fusion_head` keeps its
  input (`FusionHeadInput`: features of the strides the head uses, camera models, relative ego motion, radar
  queries) and, on the first frame of every sequence, the memory state the head started from. One `torch.save` file
  per frame, `head_inputs/head_inputs.json` with config, checkpoint sha256, dtypes, frames and bytes. Inputs keep the
  dtype the head received (`--head-inputs-fp16` halves the size and gives up bit-exact parity).
- **Re-running** (`adapters/live/gtdebug_live/head_replay.py`): builds the model from the same config and checkpoint
  (sha256 must match the saved one), then per sequence: start from the saved memory, and per frame run
  `fusion_head(input, memory)` with the What-if replay hooks (`LiveHooks`, the same code as the model server),
  call the box decoder, and pass the new memory to the next frame, exactly like the full run. Frames are written with
  the capture's own `frame_record`, so every tab reads the result.
- **What it cannot change:** encoders and data; shape-defining head parameters (trained number of queries, embed
  dim, layers: use fewer queries instead); settings applied before the fusion head (radar-query score threshold,
  calibration); a different frame stride. These are refused with the reason.
- **Fewer queries and memory:** a switched-off query ranks behind all others when the head picks what it carries to the
  next frame. The run's notes count how often one was carried all the same (0 = never; only possible when fewer queries stay on than the memory holds).

## Status
Built and unit-tested without torch (presets, refused ops, output filter, parity verdict, checkpoint check, file
layout). Not yet run on the A6000: the parity check on a real GT run is the first thing to do there.
