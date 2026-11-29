# DD-05 Compute and memory budget

Parameters, MACs and activation memory of the GT model (`sparse_detection_temporal_ground_truth_loomy`) per module, per frame and per training step, with the arithmetic shown so each number can be checked. Static analysis of the read-only reference; nothing was executed, profiled or trained.

Labels:
- **(derivation)**: closed-form arithmetic on layer definitions read in the code (conv/linear weights and BN affine parameters; MAC = multiply-accumulate of convs, linears and attention matmuls; element-wise ops, pooling, BN, activations, softmax not counted).
- **(estimate)**: memory or timing numbers that need assumptions (which tensors autograd keeps, allocator behaviour, dtype at runtime). Expect ±30%.
- **(inference)**: behaviour implied by the code, not observed.

Aliases as in `DD-02_one_frame_worked_example.md` (`YOLO/`, `YBLK/`, `MFY/`, `BIFPN/`, `CAMB/`, `CBC/`, `PPV/`, `LENC/`, `LUNET/`, `FH`, `DCA`, `GT/`, `TC/`, `XT/`) plus `XE/` = `xtorch_extensions/src/xtorch_extensions/`, `R1/` = `MM/configs/model/release_temporal_1v5r/model.py`. Module structure: `../03_module_reference.md`; shapes: `../08_tensor_reference.md` and DD-02.

GT values: B = 6 train (H100; 10 on H200), 1 eval; C = 512; Q = 896; TR = 256; N = 1152 at eval; N_t = P_dn + 1152 in training with P_dn = 10·max_b(n_b) ≤ 2500; L = 4; 5 cameras (TV 1536 x 1536 x 4, FC1 1280 x 2304); lidar grid 2304 x 768; K = 4; bf16-mixed (`MM/configs/model/release_temporal/model.py:1579`); AdamW.

Training scenarios for the DN block (illustrative): max_b n_b = 50, 100, 250 -> N_t = 1652, 2152, 3652. The "typical" training figures below use **N_t = 2152**.

---

## 0. Summary

| Quantity | GT value | Label |
|---|---|---|
| Trainable parameters | **~103 M**: TV encoder 20.6 M, FC1 encoder 20.6 M, lidar encoder 46.8 M, fusion head 15.2 M | derivation |
| Inference MACs per frame (B = 1) | **~1.85 TMAC** (3.7 TFLOP): lidar 1.44 T (78%), cameras 0.37 T (20%), head 0.04 T (2%) | derivation |
| Training MACs per sample (N_t = 2152, checkpointing on) | **~7.4 TMAC**; per H100 step (B = 6) ~44 TMAC = 89 TFLOP | derivation |
| Peak training memory, H100, B = 6, checkpointing on | ~60-80 GB, dominated by the recomputation of the whole lidar encoder in one segment | estimate |
| Same without checkpointing | ~95-100 GB (does not fit 80 GB) | estimate |
| Largest pure waste | lidar UNet stride-2 decoder level + head: 138 GMAC per frame (9.5% of the UNet); BiFPN bottom-up levels not on the path to the requested stride: 25 GMAC; dense frozen `ReduceConv1x1`: 8.5 GMAC (28% of each decoder layer) | derivation |

What dominates: the dense lidar UNet, and within it the high-resolution levels (strides 1-4: 1.07 TMAC = 74% of the UNet). The head (all decoder layers, heads, embedders) is ~2% of inference compute; the "lightweight" GT variant shrinks only the head and therefore saves ~1% (section 8).

---

## 1. Camera encoders

Per camera type one `YoloEncoder` = YOLOv4-tiny (MONOFOCAL topology) + `ModifiedBiFPNWithAlignedInputs` (192 ch) + one 1x1 `ConvBnAct2d(192 -> 64)` for the requested stride (`CAMB/:72-88`; `CBC/:54-58`; `MFY/:115-132,187-207`). The 4 TV views share one instance (flattened into the batch, `CAMB/:121-161`).

### 1.1 YOLOv4-tiny backbone (derivation, `YOLO/:282-325`; `YBLK/:139-264`)

Block structure: maxpool 2, `c2` 3x3 in->n, `c3` 3x3 n->n, `c4` 1x1 (n + n - idx)->n, `c5` 3x3 (n + in - idx)->extra, with idx = ((round32(in/2) + 64) // 64)·32 (`YBLK/:155`).

| Stage | Channels (in -> out) | idx | Params | TV MAC (per image) | FC1 MAC |
|---|---|---|---|---|---|
| Stem s4 (1x1 24->64, 2 x 3x3 32->32, 3x3 64->96) | 24 -> 96 | - | 0.08 M | 11.1 G | 13.9 G |
| Block 0 s8 | 96 -> 128 (n 96) | 32 | 0.37 M | 13.5 G | 16.9 G |
| Block 1 s16 | 128 -> 192 (n 160) | 64 | 0.84 M | 7.8 G | 9.7 G |
| Block 2 s32 | 192 -> 384 (n 256) | 64 | 2.48 M | 5.7 G | 7.1 G |
| Block 3 s64 | 384 -> 448 (n 320) | 128 | 4.52 M | 2.6 G | 3.3 G |
| Block 4 s128 | 448 -> 640 (n 384) | 128 | 7.18 M | 1.0 G | 1.3 G |
| **Backbone** | | | **15.46 M** | **41.7 G** | **52.1 G** |

Check for block 0 at TV (192 x 192 = 36,864 px): c2 96·96·9 = 82,944; c3 82,944; c4 160·96 = 15,360; c5 160·128·9 = 184,320; sum 365,568 MAC/px x 36,864 = 13.48 G.

### 1.2 Modified BiFPN (derivation, `BIFPN/:46-130,196-252,368-433`)

- Alignment 1x1 (with bias): (128 + 192 + 384 + 448 + 640)·192 + 5·192 = 345,024 params.
- Top-down (4 modules, s128 -> s8): `ConvTranspose2d(192, 192, 2, 2)` (147,456 params) + fusion + 3x3 group conv (groups = 192/32 = 6: 32·192·9 = 55,296 params); the last module (output s8) uses a `SharedNeckBlock` with 1x1 192->192 + full 3x3 192->192 (36,864 + 331,776).
- Bottom-up (4 modules, s8 -> s128): maxpool + 3-input fusion + `SharedNeckBlock`: 1x1 192->192, 3x3 192->192, 3x3 320->192 (36,864 + 331,776 + 552,960 = 921,600 params and MAC/px).
- **Total 5.16 M params per instance**; MACs TV 28.8 G, FC1 36.0 G per image. Split (TV): top-down [s64, s32, s16, s8] = [0.05, 0.21, 0.85, 14.95] G, bottom-up [s16, s32, s64, s128] = [8.49, 2.12, 0.53, 0.13] G, alignment 1.48 G.

The s8 top-down conv (full 3x3 at 192 ch on 36,864 px = 12.2 G) dominates the neck.

### 1.3 Final encoding and totals

`ConvBnAct2d(192 -> 64)`: 12,416 params; TV s16 96 x 96: 113 MMAC per image; FC1 s8 160 x 288: 566 MMAC.

| Encoder | Params | MAC per image | Images | MAC per frame |
|---|---|---|---|---|
| TV (shared) | 20.63 M | 41.7 + 28.8 + 0.11 = 70.6 G | 4 | 282.5 G |
| FC1 | 20.63 M | 52.1 + 36.0 + 0.57 = 88.7 G | 1 | 88.7 G |
| **Cameras** | **41.3 M** | | | **371 G** |

Correction to the design study (`../../design_study/encoders/README.md` §0, §1.1): its "~33 M parameters, ~0.22 TMAC for 5 images" counts the YOLO backbones only (4 x 41.7 + 52.1 = 219 G) and estimates the BiFPN at 0.5-1.5 M; with the neck derived layer by layer it is 5.16 M per instance and 0.15 TMAC per frame, so the cameras are ~41 M parameters and ~0.37 TMAC.

## 2. Lidar encoder

### 2.1 Voxeliser (`PPV/:330-396`)

VFE `Linear(10, 64)` + MAPE `Linear(10, 64)`: 2 x 704 = **1,408 params**; 2·10·64·460,800 points = **0.59 GMAC** per sample (on all 460,800 slots including NaN padding, inference). Scatter: dense [B, 1,769,472, 64] f32 grid (section 6.2).

### 2.2 UNet per level (derivation, `LUNET/:48-144`; ResNet block = 3x3 + 3x3 + 1x1 projection when shape changes, `XT/nn/blocks/resnet/resnet_stage.py:26-125`)

| Level | Map | Channels | Params | MAC per sample |
|---|---|---|---|---|
| Stem s1 (3 x conv 3x3) | 2304 x 768 | 64 -> 64 | 0.11 M | 195.7 G |
| Enc s2 (3 res blocks) | 1152 x 384 | 64 -> 128 | 0.82 M | 362.4 G |
| Enc s4 (2) | 576 x 192 | 128 -> 256 | 2.10 M | 231.9 G |
| Enc s8 (2) | 288 x 96 | 256 -> 384 | 4.97 M | 137.3 G |
| Enc s16 (2) | 144 x 48 | 384 | 5.46 M | 37.7 G |
| Enc s32 (2) | 72 x 24 | 384 | 5.46 M | 9.4 G |
| Enc s64 (2) | 36 x 12 | 384 | 5.46 M | 2.4 G |
| Dec s32 (up 3x3 + 2 res on 768 -> 384) | 72 x 24 | 384 | 8.26 M | 14.3 G |
| Dec s16 | 144 x 48 | 384 | 8.26 M | 57.1 G |
| Dec s8 (640 -> 256) | 288 x 96 | 256 | 4.30 M | 118.7 G |
| Dec s4 (384 -> 128) | 576 x 192 | 128 | 1.23 M | 135.9 G |
| Dec s2 (192 -> 64) | 1152 x 384 | 64 | 0.31 M | 135.9 G |
| Heads s32 / s16 / s8 / s4 / s2 (1x1 -> 64) | | | 0.08 M | 0.04 / 0.17 / 0.45 / 0.91 / 1.81 G |
| **UNet** | | | **46.82 M** | **1442 G** (encoder 977, decoder 462, heads 3.4) |

Check for the stem: 3 · (64·64·9) · 1,769,472 = 195.7 G. Check for Enc s2 (442,368 px): block 1 = 64·128·9 + 128·128·9 + 64·128 (projection) = 229,376 MAC/px = 101.5 G; blocks 2 and 3 = 2 · 128·128·9 = 294,912 MAC/px = 130.5 G each; total 101.5 + 2 · 130.5 = 362.4 G, matching the table.

This verifies the design study (DC-E-08: 46.8 M, 0.98 T encoder, 0.46 T decoder, stem 0.20 T, stride-2 level 0.14 T).

### 2.3 Lidar embedder (head side)

`ConvBnAct2d(64 -> 512)` on full maps (`SD/head.py:515-524`): s4 110,592 cells x 64 x 512 = **3.62 GMAC**; s32 1,728 x 32,768 = 56.6 MMAC; 33,792 params (one module for both levels).

## 3. Fusion head

### 3.1 Per-layer MACs (derivation)

Per decoder layer with N tokens, C = 512, FFN 2048, 7 maps (5 cameras at 64 ch, 2 lidar levels at 512 ch):

| Component | Formula | N = 1152 | N = 2152 | N = 3652 |
|---|---|---|---|---|
| SA projections (q, k, v, out) | 4·N·C² | 1.21 G | 2.26 G | 3.83 G |
| SA scores + weighted sum | 2·N²·C | 1.36 G | 4.74 G | 13.66 G |
| PositionPredictor | N·C·3 | 0.002 G | 0.003 G | 0.006 G |
| Bilinear sampling (4 taps) | N·4·(5·64 + 2·512) | 0.006 G | 0.012 G | 0.020 G |
| CameraEmbedder (5 cameras) | N·5·64·C | 0.19 G | 0.35 G | 0.60 G |
| **ReduceConv1x1 (dense frozen 1x1, 3584 -> 512)** | N·7·C·C | **2.11 G** | 3.95 G | 6.70 G |
| output_proj | N·C² | 0.30 G | 0.56 G | 0.96 G |
| FFN 512 -> 2048 -> 512 | 2·N·C·2048 | 2.42 G | 4.51 G | 7.66 G |
| **Layer total** | | **7.60 G** | **16.39 G** | **33.43 G** |
| x 4 layers | | 30.4 G | 65.6 G | 133.7 G |

- `ReduceConv1x1` is a real `nn.Conv2d(3584, 512, 1)` whose fixed weights are 1 at 7 positions per output channel and 0 elsewhere (`XT/nn/blocks/reduce_conv.py:56-71`), so it performs 1.835 M MACs per token to compute 3,584 additions (99.8% of the MACs multiply by zero). It is 28% of each eval layer. The design-study figure "~5.5 G per layer" (`../../design_study/fusion_decoder/README.md` DC-F-09) omits it.
- Self-attention scales as N²: 18% of the layer at N = 1152, 29% at 2152, 41% at 3652.
- At eval the self-attention runs the explicit per-head path that materialises the weights (`XT/nn/blocks/sliced_multihead_attention.py:393-475`), not SDPA (inference: eval is not `self.training`, `:289`).

### 3.2 Other head parts per frame (derivation)

| Part | Formula | N = 1152 | Params |
|---|---|---|---|
| Query embedder (learned + memory + DN) | N·(3·C + C²) | 0.30 G | 265,728 (+2,688 refs, 512 type) |
| CalibEmbedder | 5·(14·256 + 256·512) | 0.7 M | 136,448 |
| PredictionHead (shared, run 4 times) | 4·N·(4·C² + 26·C) | 4.89 G | 1,066,010 |
| Matcher cost matrix (training) | ~4·B·N·n·(K + 8) element ops | < 0.1 G | 0 |

Head parameters (from `../03_module_reference.md` §21): ~15.2 M trainable live; plus 7.34 M frozen (`ReduceConv1x1` 4 x 1,835,008) and ~4.2 M dead (`_w_folded/_b_folded`) and 34 k dead radar parts.

### 3.3 Matcher (training only)

- Cost tensor `(T=1, L=4, B=6, Q=1152, N=max_b n_b)` per cost term, stacked and summed (`XE/matching/hungarian_matcher.py:173-185`). At max_b n_b = 250: 4·6·1152·250 = 6.9 M entries = 27.6 MB f32 per term (derivation).
- 24 rectangular assignment problems (4 layers x 6 samples) of n_b x 1152, solved by `hungarian_with_end_indices_from_cost_jumbo` (`:223-227`); "jumbo" because Q = 1152 exceeds the standard kernel's 1024 workers (`:221-224`; `GT/:224-227`). Work per problem is O(n²·Q) for shortest-augmenting-path solvers (inference: kernel source not read) = 250²·1152 = 72 M elementary steps, 1.7 G for all 24: negligible versus 44 TMAC, but followed by `torch.cuda.current_stream().synchronize()` (`:255`), which serialises the step (F-17b).
- DN predictions are not matched.

### 3.4 DN overhead

| max_b n_b | N_t | Decoder + heads fwd | vs eval (35.3 G) | Mask [B·8, N_t, N_t] bool | SDPA bias [B, 8, N_t, N_t] bf16 (per layer, transient) |
|---|---|---|---|---|---|
| 0 (eval) | 1152 | 35.3 G | 1.0x | - | - |
| 50 | 1652 | 54.0 G | 1.5x | 131 MB | 262 MB |
| 100 | 2152 | 74.7 G | 2.1x | 222 MB | 445 MB |
| 250 | 3652 | 149.2 G | 4.2x | 640 MB | 1.28 GB |

- Relative to the whole training step DN adds 2-6% of MACs (derivation: at N_t = 2152, (74.7 - 35.3) G x ~3.5 (fwd + bwd + recompute) = 138 G of 7.4 T per sample).
- Padded DN slots: P_dn = 10·max_b n_b but only 10·n_b are real, so the padded fraction is 1 - mean(n_b)/max(n_b). Illustrative batch n_b = (20, 35, 50, 60, 80, 100): 42.5% of DN tokens are padding; they still run cross-attention, FFN and the head (`../03_module_reference.md` §20).
- The mask is built per head with `repeat_interleave(8)` (`SD/denoising.py:457`) although it is identical for all heads, and re-inverted into a new [B, 8, N_t, N_t] tensor in every layer (`XT/nn/blocks/sliced_multihead_attention.py:240-241`).

---

## 4. Per-frame inference total (B = 1, derivation)

| Module | MAC | Share |
|---|---|---|
| TV cameras (4 x 70.6 G) | 282.5 G | 15.2% |
| FC1 camera | 88.7 G | 4.8% |
| Voxeliser | 0.6 G | 0.0% |
| Lidar UNet | 1442.0 G | 77.8% |
| Lidar embedder s4 + s32 | 3.7 G | 0.2% |
| Query embedder | 0.3 G | 0.0% |
| Decoder 4 layers (SA 10.3 + CA 10.5 + FFN 9.7) | 30.4 G | 1.6% |
| Prediction head x 4 | 4.9 G | 0.3% |
| **Total** | **~1853 G = 1.85 TMAC** | |

Inference memory, B = 1 (estimate): weights ~115 M x 4 B = 0.46 GB f32; peak activations ~2-3 GB, set by the dense f32 voxel grid (453 MB per copy, 2-4 copies in flight) and the stride-1/2 UNet tensors (113 M and 57 M elements per tensor).

## 5. Training compute per step

Per sample, N_t = 2152, H100 setting (lidar encoder and YOLO backbones checkpointed, `LENC/:111-115`; `YOLO/:346-348`; `GT/:257-259`; decoder layers always, `SD/transformer.py:215-228`):

| Part | Forward | Backward (≈ 2x fwd) | Recompute | Total |
|---|---|---|---|---|
| Lidar (voxeliser + UNet) | 1442.6 G | 2885 G | 1442.6 G | 5770 G |
| Cameras | 371.2 G | 742 G | 218.9 G (YOLO only; BiFPN not checkpointed) | 1332 G |
| Lidar embedder | 3.7 G | 7.4 G | - | 11 G |
| Decoder (4 layers) + query embedder | 66.2 G | 132 G | 65.6 G | 264 G |
| Prediction head x 4 | 9.1 G | 18.3 G | - | 27 G |
| **Per sample** | 1893 G | 3785 G | 1727 G | **~7.4 TMAC** |
| **Per step, B = 6** | | | | **~44 TMAC = 89 TFLOP** |

- Lidar = 78% of training compute; without checkpointing a step would be ~34 TMAC (-23%).
- Backward of the frozen `ReduceConv1x1` has no weight gradient but its input gradient is another dense 3584 x 512 matmul (inference), so it costs fwd + dgrad + recompute = 3 x 15.8 G = 47 G per sample.
- Timing (estimate): H100 SXM dense bf16 ≈ 990 TFLOP/s; 89 TFLOP at 30-40% utilisation ≈ 0.22-0.30 s of GPU compute per step, before data loading, the matcher sync and the per-subloss `.item()` syncs (F-17b). Large-spatial, 64-channel convolutions (stem, s2) are memory-bandwidth bound, so utilisation there is likely lower (inference).

## 6. Activation memory (training, bf16-mixed)

### 6.1 Method (estimate)

For each `ConvNormAct2d`, autograd keeps the conv output (BN input), the BN output (activation input) and the activation output (next conv input): ~3 tensors of output size; a ResNet block keeps ~9 output-size tensors (conv1 3, conv2 2, add, act, projection 2). Element counts are summed from the layer tables (computed alongside section 2.2) and multiplied by 2 bytes. No in-place activations are configured (inference).

### 6.2 Per sample

| Block | Elements kept | Memory per sample | Label |
|---|---|---|---|
| Voxeliser: per-point tensors [460,800 x 64] f32 (VFE, MAPE logits, softmax (f32 under autocast), product, two masked copies) | ~6 x 29.5 M | ~0.65 GB | estimate |
| Voxeliser: dense grid [1,769,472 x 64] f32 (zeros, amax result, sum result, /2) + bf16 contiguous copy for the first conv | 4 x 113 M f32 + 113 M bf16 | ~2.0 GB | estimate |
| UNet stem s1 | 1019 M | 2.0 GB | estimate |
| UNet enc s2 | 1302 M | 2.6 GB | estimate |
| UNet enc s4..s64 | 679 M | 1.4 GB | estimate |
| UNet dec s32..s4 | 576 M | 1.2 GB | estimate |
| UNet dec s2 + s2 head | 764 M | 1.5 GB | estimate |
| **Lidar encoder** | | **~11 GB (upper estimate; plausibly 8-11 GB)** | estimate |
| YOLO per TV image / FC1 | 175 M / 219 M | 0.35 / 0.44 GB | estimate |
| BiFPN per TV image / FC1 | ~108 M / ~134 M | 0.22 / 0.27 GB | estimate |
| **Cameras (5 images)** | | **~3.0 GB**; ~1.2 GB with YOLO checkpointed | estimate |
| Lidar embedder s4 (conv out, BN out, ReLU6 out; 56.6 M each) | 170 M | 0.34 GB | estimate |
| One decoder layer at N_t = 2152 (if not checkpointed): f32 copy of the s4 map for `grid_sample` (226 MB, inference), SA bias/probs 74-220 MB, sampled concat [3584 x 2152] 15 MB, FFN 4 x 8.8 MB, misc | | ~0.35-0.5 GB | estimate |
| Prediction heads x 4, losses | | ~0.1 GB | estimate |
| Images f32 + points | | 0.16 GB | derivation |

Sanity bound (inference): the H200 setting trains B = 10 **without** checkpointing (`GT/:257-259,329-331`). If that configuration fits in 141 GB, then (141 - 2.1 static) / 10 = 13.9 GB per sample minus ~2.3 GB head activations leaves at most ~11.6 GB for lidar + cameras, so the upper estimate above (11.4 + 3.0 = 14.4 GB) is up to ~25% high.

### 6.3 Step peak, B = 6

Static memory: 103.3 M trainable x 16 B (f32 weight, grad, AdamW m and v) = 1.65 GB, + frozen/dead 11.5 M x 4 B = 0.05 GB, + DDP gradient buckets ~0.4 GB ≈ **2.1 GB**.

| Setting | Resident after forward | Peak | Label |
|---|---|---|---|
| H100, checkpointing on (default) | static 2.1 + inputs 1.0 + cameras 6 x 1.2 = 7.2 + lidar embedder 2.0 + decoder checkpoint inputs, mask, layer outputs, heads ~1.2 ≈ 13.5 GB | backward of the lidar checkpoint recomputes the **whole** voxeliser + UNet for all 6 samples in one segment (`LENC/:111-115`): +~50-66 GB -> **~60-80 GB** | estimate |
| H100, checkpointing off | static 2.1 + inputs 1.0 + lidar 6 x 8-11 = 48-66 + cameras 18 + embedder 2 + decoder 4 x 6 x 0.45 = 11 + heads 0.6 ≈ **83-100 GB** | exceeds 80 GB | estimate |
| H200, B = 10, off | ≈ 1.67x the activation part of the line above ≈ 125-160 GB vs 141 GB | | estimate |

Observations:
- Checkpointing the lidar encoder as one segment does not lower the lidar peak; it only avoids holding the lidar activations at the same time as camera and head activations. Per-stage checkpointing (stem, each encoder stage, each decoder stage) would cap the transient at roughly the largest stage (stem 2 GB or enc s2 2.6 GB per sample) (inference).
- The decoder checkpoint mainly saves the per-layer f32 copy of the s4 lidar map (inference: `grid_sample` is in autocast's widest-type promotion list and the grid is f32 because the f32 anchors are added to the bf16 offsets) and the attention bias/probabilities.
- The DN mask is small at typical box counts (222 MB at max_b n_b = 100) but grows to 640 MB + 1.28 GB bias per layer call at the 250-box cap.

## 7. Wasted or avoidable compute (per frame forward unless stated)

| Item | MAC (fwd) | Memory | Evidence | Fix (cost) |
|---|---|---|---|---|
| UNet decoder level s2 + its head: built because `backbone_strides = [2, 4, 8, 16, 32]` is hard-coded, output discarded | **137.7 G** (9.5% of UNet; ~550 G per training sample incl. bwd + recompute) | 764 M elements = 1.5 GB per sample | `LENC/:77-86,151-160`; `LUNET/:106-125` | build decoder only down to `min(output_strides)` (DC-E-08) |
| Unused UNet heads s8, s16 | 0.62 G | small | `LUNET/:134-144` | same (F-17) |
| BiFPN bottom-up modules not on the path to the requested stride (TV s16 needs only the first; FC1 s8 needs none) | TV 4 x 2.79 + FC1 14.10 = **25.3 G** (7% of camera MACs) | ~0.1 GB per sample | `MFY/:187-207`; `XT/nn/necks/bifpn/bifpn.py:143-157`; `CAMB/:148-161` | truncate the bottom-up path per requested stride |
| Dense frozen `ReduceConv1x1` | 4 x 2.11 = **8.5 G** eval; 47 G per training sample | [B, 3584, 1, N_t] concat kept | `XT/nn/blocks/reduce_conv.py:56-71`; `DCA:601-609` | `x.view(B, 7, 512, 1, N).sum(1)` (bit-identical up to summation order) |
| Lidar s4 embedder on the full 576 x 192 map instead of on the samples | 3.62 G (vs 1152·4·2·64·512 = 0.30 G after sampling) | 0.34 GB per sample + 226 MB f32 copies per layer | `SD/head.py:515-524` | move after sampling (changes where ReLU6/BN act; retrain) (F-17) |
| Empty pillars: dense convs on the full 2304 x 768 grid; strides 1-4 cost 1.07 T (74% of the UNet) | unknown fraction of 1.07 T | voxel grid 0.45 GB per copy | `PPV/:375-396`; DC-E-06 | sparse convolution or multi-z sparse pillars; measure occupancy first |
| DN padding slots | up to ~40% of DN tokens (illustrative batch) | quadratic in N_t | `SD/denoising.py:341-361` | per-sample DN count or group sorting |
| Mask replicated per head and re-inverted per layer | 0 | 8x the needed bool mask; one extra [B, 8, N_t, N_t] per layer | `SD/denoising.py:457`; `XT/nn/blocks/sliced_multihead_attention.py:240-241` | build [B, 1, N_t, N_t] and broadcast |
| VFE/MAPE on all 460,800 point slots, padding included | 0.59 G | 0.65 GB per sample | `PPV/:363-373` | compact valid points first (minor) |

## 8. Variants

### 8.1 Lightweight GT (`_apply_temporal_gt_lightweight_overrides`, `GT/:715-741`)

Changes: Q = 512, TR = 128 (N = 640), lidar `output_strides = (4,)` (6 maps), B = 8; C = 512 and 4 layers unchanged.

| Part | GT | Lightweight | Note |
|---|---|---|---|
| Lidar UNet | 1442 G | **1442 G** | `backbone_strides` is fixed (`LENC/:77`): the s32 level is still computed, only not sampled |
| Cameras | 371 G | 371 G | unchanged |
| Lidar embedder | 3.68 G | 3.62 G | s32 embedding dropped |
| Decoder per layer | 7.60 G | 3.72 G (SA 1.09, ReduceConv 1.01, FFN 1.34, other 0.28) | derivation |
| Decoder + heads | 35.3 G | 14.9 + 2.7 = 17.6 G | |
| **Per frame** | **1853 G** | **~1835 G (-1%)** | |
| Training memory per GPU | B = 6 | B = 8: encoder activations +33% | the lidar recompute peak at B = 8 is ~65-88 GB (estimate) |

The docstring motivates the variant as "2xH100-friendly" with a reduced "attention/memory cost" (`GT/:718-723`), but the head it shrinks is ~2% of compute and a minority of memory, and the batch increase from 6 to 8 raises the dominant encoder memory (inference).

### 8.2 1v5r (online)

C = 256, 256 learned + 32 radar + 192 memory = **N = 480**, 4 layers, FFN 2048, 2 maps (FC1 + radar) (`TC/:329,333`; `SD/sparse_detection_parameters.py:211`; `R1/:352-359`; `../../design_study/fusion_decoder/README.md` §0).

| Part | GT | 1v5r | Ratio |
|---|---|---|---|
| Decoder per layer | 7.60 G | SA 0.244 + camera emb 0.008 + radar emb (64 -> 256 after sampling) 0.008 + ReduceConv (2 maps) 0.063 + out 0.031 + FFN 0.503 = **0.857 G** | 8.9x |
| Decoder + heads per frame | 35.3 G | 3.4 + 0.5 = 3.9 G | 9x |
| Encoders | 1.82 T | FC1 trifocal YOLO ~52 G (neck not derived) + radar ~5.6 G (design study) | ~25-30x (inference, neck excluded) |
| Decoder params | 4 x 3.42 M | 4 x ~1.39 M (SA 262 k, FFN 1.05 M, out 66 k, rest 6 k) | 2.5x |
| FFN share of decoder | 32% | 59% | FFN 8x C in 1v5r (C-8 of the fusion study) |

GT spends its budget in the encoders; 1v5r spends most of its head in the FFN.

---

## 9. What dominates (ranking)

1. Lidar UNet high-resolution levels (stem + s2 + s4 encoder, s4 + s2 decoder): 1.07 TMAC per frame and ~9 GB activations per training sample.
2. Camera YOLO + BiFPN: 0.37 TMAC, of which the BiFPN s8 top-down conv is 4 x 15.0 + 18.7 = 78.5 G.
3. Head: 35 GMAC at eval; in training the self-attention score term 2·N²·C grows with (P_dn + 1152)² and becomes the largest single term of a layer above N_t ≈ 2048 (derivation: 1024·N² > 2·512·2048·N, the FFN), and larger than the whole rest of the layer above N_t ≈ 5280 (1024·N² > 5.41 M·N).

---

## Candidate findings

| ID | Finding | Evidence | Confidence |
|---|---|---|---|
| F-48 (DD05-C1) | `ReduceConv1x1` performs the fixed sum as a dense 3584 -> 512 1x1 convolution: 2.11 GMAC per layer at N = 1152 (28% of each eval decoder layer, 8.5 G per frame; ~47 G per training sample incl. dgrad and recompute) to compute additions; 99.8% of the weights are zero | `XT/nn/blocks/reduce_conv.py:56-71`; `DCA:609` | High (code); cost derived |
| F-126 (DD05-C2) | The camera estimate in the design study (~33 M params, ~0.22 TMAC) omits the BiFPN neck, which is 5.16 M params and 28.8 G (TV) / 36.0 G (FC1) per image; cameras are ~41 M params and ~0.37 TMAC per frame | `BIFPN/:46-130,196-252,368-433`; `CBC/:57-58` | High (derivation) |
| F-126 (DD05-C3) | The BiFPN always runs its full bottom-up path although TV consumes only bottom-up s16 and FC1 only top-down s8: 25.3 GMAC per frame (7% of camera MACs) produce unused outputs | `MFY/:187-207`; `XT/nn/necks/bifpn/bifpn.py:143-157`; `CAMB/:148-161`; `GT/:266-283` | High (code); magnitude derived |
| F-127 (DD05-C4) | The lidar encoder (voxeliser + UNet) is checkpointed as one segment, so the backward recomputation materialises all lidar activations of the whole batch at once (~8-11 GB per sample, ~50-66 GB at B = 6, estimate): the H100 peak is set by this recompute and checkpointing barely lowers the lidar peak | `LENC/:111-115` | Medium (mechanism certain; magnitude estimated) |
| F-127 (DD05-C5) | The PointPillars scatter builds a dense f32 [B, 1.77 M, 64] grid and keeps ~4 full copies (zeros, amax, sum, /2) plus a bf16 copy for the first conv: ~2 GB per sample in training, independent of occupancy | `PPV/:375-396` | Medium (tensor count from code; retention by autograd inferred) |
| F-128 (DD05-C6) | Under bf16 autocast `grid_sample` is a widest-type op and the sampling grid is f32 (f32 anchors + bf16 offsets), so each layer likely casts the 512-ch s4 lidar map to f32: 226 MB per sample per layer call (1.36 GB at B = 6), plus an f32 input gradient of the same size | `DCA:581-587,697-701`; `SD/head.py:515-524`; autocast policy (inference) | Medium-low (runtime dtype not observed; verify with a forward hook on `grid_sample` inputs) |
| F-37 (DD05-C7) | The "lightweight" GT variant reduces only the head (N 1152 -> 640, one lidar level) but keeps the full lidar UNet (`backbone_strides` hard-coded) and cameras: ~1% fewer MACs per frame, while its batch 8 (vs 6) raises the dominant encoder activation memory by 33% | `GT/:715-741`; `LENC/:77` | High (code); memory effect estimated |
| F-76 (DD05-C8) | The DN hybrid mask is materialised per head (`repeat_interleave(8)`) and inverted into a new [B, 8, N_t, N_t] tensor in every layer; at the 250-box cap that is 640 MB stored + 640 MB per layer call, 8x more than a broadcastable [B, 1, N_t, N_t] mask | `SD/denoising.py:452-457`; `XT/nn/blocks/sliced_multihead_attention.py:240-241` | High (code); sizes derived |
| F-17 (DD05-C9) | Strides 1-4 of the dense UNet cost 1.07 TMAC per frame (74% of the UNet, 58% of the whole model) on a grid whose occupancy is unmeasured; this is the single largest lever for a sparse or multi-z lidar backbone (DC-E-06) | `LUNET/:48-125`; section 2.2 | High (derivation); saving depends on measured occupancy |
