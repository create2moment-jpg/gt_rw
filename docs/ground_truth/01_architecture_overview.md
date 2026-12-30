# 01 Architecture overview

The GT model finds every road user around the car in 3D and gives it an ID that stays from frame to frame. It runs offline, on recordings, to produce labels. It looks through five cameras and the reference lidar, not the radar.

![The GT model: sensors become maps, each query looks things up, boxes come out, the memory links the frames](../figures/gt_model.svg)

**The idea in one sentence:** instead of searching every spot of the scene, the model asks 1152 fixed questions, "is there an object near here?", and each question (a *query*) looks up its own evidence.

## Follow one car through one frame

1. **The sensors become maps.** Each camera image turns into a grid of numbers that says what is where in the image. The lidar points turn into two grids seen from above, one fine (0.5 m cells) and one coarse (4 m cells). Together: seven maps.
2. **1152 queries start.** 896 begin at places learned in training, the same in every frame. The other 256 come from the frame before: the car we saw there starts where it should be now.
3. **Each query looks things up.** It picks **one** point in the world. This point is projected into all five images and both lidar maps, and what stands there is added up. The queries also compare notes, so that two of them do not report the same car.
4. **Four times in a row.** Each of the four decoder layers may pick a new point, always starting from the same place.
5. **Each query answers.** Place (at most 10 m from its starting place on each axis), size, heading, speed, class and a score. The best 256 become boxes.
6. **The best 256 are remembered** and start the next frame.

> [!NOTE]
> Every number of every step, for one real frame: [One GT frame, worked end to end](deep_dives/DD-02_one_frame_worked_example.md).

## How a car keeps its ID

```mermaid
flowchart LR
  A["Query without ID"] -->|"score 0.35 or more"| B["Gets a new ID"]
  B -->|"score stays at 0.25 or more"| B
  B -->|"score below 0.25<br/>in 5 frames"| D["ID ends"]
  B -->|"not among<br/>the best 256"| E["Forgotten at once"]
  D -->|"seen again"| A
  E -->|"seen again"| A
```

Two different ends: a car that is hard to see for a while keeps its ID for four bad frames, about two seconds. A car pushed out of the best 256, in a crowded scene, is forgotten at once. In both cases it comes back with a **new** ID. A score of 0.35 or more sets the count of bad frames back to zero.

## Where the computing goes

![Lidar encoder 78 % of the computing, camera encoders 20 %, queries, decoder and head 2 %](../figures/gt_compute.svg)

- To make the model **faster**, change the lidar encoder. A smaller decoder saves almost nothing.
- To make it **decide better**, the decoder is cheap to extend: more layers or more look-up points cost little computing.

The sums behind it: [Compute and memory budget](deep_dives/DD-05_compute_memory_budget.md). What to do on the A6000: [Speed](../improvement_plans/topics/speed.md).

## What this design cannot do well

These are choices in the design, read in the code. How much each one costs on real data is **not measured yet**.

| By design | What can go wrong | Finding | What we could do |
|---|---|---|---|
| Queries start at learned places, not where the sensors see something | an object far from every starting place is missed | [Query lifecycle](04_query_lifecycle.md) | [full redesign](../improvement_plans/gt_full_power/DESIGN.md) |
| The look-up starts from the same place in all four layers | the search does not close in on the object | [F-13](11_findings.md#f-13-no-iterative-refinement) | [G-7](../improvement_plans/configs/gt_lidar_camera/G-7_reference_refinement.md) |
| One look-up point per query, all sensors added with equal say | a large car is judged by one spot; a blinded camera counts as much as the lidar | [F-12](11_findings.md#f-12-single-point-unweighted-sum) | [full redesign](../improvement_plans/gt_full_power/DESIGN.md) |
| Only the best 256 are remembered | IDs break in crowded scenes | [F-32](11_findings.md#f-32-implicit-track-death-via-memory-eviction) | [G-3](../improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md) |
| At most 256 boxes per frame | objects are missing when there are more | [F-01](11_findings.md#f-01-top-256-vs-300-detections) | count first: [card C2](../improvement_plans/cards/C2_saturation_and_cap_counts.md) |
| It only looks back, one frame at a time, although the whole recording is there | what later frames show clearly does not help earlier ones | [F-20](11_findings.md) | [G-3](../improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md), [full redesign](../improvement_plans/gt_full_power/DESIGN.md) |
| Between frames an object moves straight on at constant speed | braking and turning cars start the next frame in the wrong place; frames are about 0.47 s apart | [F-99](11_findings.md#f-99-gt-frame-spacing) | [G-3](../improvement_plans/configs/gt_lidar_camera/G-3_offline_tracking.md) |

## Training is different in four points

| | Training | Running on recordings |
|---|---|---|
| Queries | 1152, plus practice queries: labels moved a little that the model must move back | 1152 |
| Which answers count | those of all four layers | the last layer |
| Sensors | now and then one sensor is hidden, so the model learns to cope (10 % per sample) | all |
| Sequences | pieces of 10 frames, one frame per step; the error is not traced back through time | whole recordings |

About 5 % of the training samples carry manual labels and 95 % automatic ones. Details: [Training and losses](06_training_and_losses.md).

## Against the release model

The GT model is the bigger, offline sister of the model in the car: with the reference lidar, finer camera maps, a wider decoder (512 numbers per query), more queries (896 instead of 256) and more memory (256 instead of 64). It does not have to run in real time.

## Read on

| Question | Page |
|---|---|
| What happens to a query from birth to death? | [Query lifecycle](04_query_lifecycle.md) |
| How exactly is a point looked up in an image? | [Features and sampling](05_feature_extraction_and_sampling.md) |
| How does tracking behave, and where does it fail? | [Inference and tracking](07_inference_and_tracking.md) |
| Which setting does what? | [Configuration](02_configuration_reference.md) |
| How is it scored? | [Evaluation](12_evaluation_and_visualization_infra.md) |
| Where is it in the code? | [Code navigation](09_code_navigation.md) |
| What does a word mean? | [Glossary](10_glossary.md) |

## For the developer: facts and sources

Config `sparse_detection_temporal_ground_truth_loomy`, builder `GT/model.py:235`. `MM/` = `xtorch_usecases/src/xtorch_usecases/multimodal/`, `SD/` = `MM/tasks/sparse_detection/`, `GT/` = `MM/configs/model/sparse_detection_temporal_ground_truth/`, `TC/` = `MM/configs/model/sparse_detection_temporal/task_config.py`. Read in the code, not run.

| Part | Value | Source |
|---|---|---|
| Inputs | 4 TV cameras, FC1, REF_LIDAR, temporal state, relative odometry; radar only in `_5v5r1l` | `GT/definitions.py:56-62` |
| Range | x −96 to 192 m, y −48 to 48 m, z −5 to 5 m | `MM/configs/geometry.py:124-131` |
| Camera encoders | YOLOv4-tiny, 64 channels; TV stride 16, FC1 stride 8; no lifting into the top view | `GT/model.py:262-283`; `MM/components/multimodal_encoder.py:620` |
| Lidar encoder | PointPillars, 2304 x 768 pillars of 0.125 m, then UNet; strides 4 `[B,64,576,192]` and 32 `[B,64,72,24]`; widened to 512 before sampling | `GT/model.py:406-419` |
| Queries | 896 learned (zero content) + 256 memory; no selection from data | `GT/model.py:187-232`; `SD/fusion_head.py:715-976` |
| Decoder | 4 layers, width 512, post-norm: self-attention, 1-point sampling with fixed sum, FFN | `SD/transformer.py:111-311` |
| Head | shared by all layers: position residual ±10 m, log size, sin/cos yaw, velocity, acceleration, yaw rate, lights, class | `SD/fusion_head.py:1365-1485` |
| Output | top 256 boxes with track ID; new memory; entropy for active learning | `SD/fusion_head.py:126-486`; `SD/head.py:343-347` |
| Memory | embedding, position, velocity, track ID, misses of 256 tokens; one frame deep because of ONNX | `SD/memory_manager.py`; F-20 |
| Track rule | birth 0.35, miss below 0.25, ends above 4 misses | `xtorch/.../track_id_manager.py:76-101` |
| Training | Hungarian matching per layer with a bias for memory queries, focal + L1/SmoothL1, denoising queries (10 groups), uncertainty weighting, bf16 | `SD/fusion_head_loss.py`; `xtorch/.../temporal_training_module.py` |
| Hidden sensors | p = 0.1 per sample; does nothing at batch size 1 (F-57) | `SD/head.py:892-946` |
| Labels in training | 5 % manual, 95 % automatic | `GT/model.py:353-360` |
| Camera model | all cameras as cylinders, also the deformed-cylinder TV cameras (F-11, reported) | `SD/head.py:374-382` |
| Scoring | `evil` and `SD/metrics/`: detection, tracking (motmetrics, HOTA), PR curves | [page 12](12_evaluation_and_visualization_infra.md) |
| Export | PyTorch or ONNX (opset 18) | `GT/model.py:435-458` |

Evidence notes: `docs/research/discovery/`. All tensors: [Tensor reference](08_tensor_reference.md). Components: [Module reference](03_module_reference.md). Findings: [11](11_findings.md).
