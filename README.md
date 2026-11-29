# RSO-3D

**Open-Vocabulary 3D Object Detection with Cross-Fitted Residual Surface Ownership and Instance-Level Candidate Selection**

RSO-3D supplements a frozen open-vocabulary detector with additional detections. It compares paired explanations of held-out RGB-D surface patches with and without a candidate box. An instance-level selector learns from misses among annotated base categories, rewards each recovered instance once, and penalizes excess additions. Inference preserves the existing boxes, labels, and confidence scores.

## What this repository contains

- The cross-fitted surface kernel and the feature remeasurement routine for an existing candidate pool.
- The full P5 supplemental head, source-aware reject choice, and supervised instance-level objective.
- The SUN RGB-D and ScanNetV2 calibration and score placement rules. The portable CLI fits, calibrates, and runs the selector on prepared scene archives.

The released interface starts from frozen reference predictions, candidate geometry, and semantic hypotheses. The raw datasets, upstream detector and semantic encoder, frozen FMAR-3D assets, prepared dataset caches, and native benchmark evaluator are external inputs. Reproducing a paper result requires its specific checkpoints, candidate pool, data splits, and evaluator. In particular, the ScanNetV2 32-scene development comparison uses its own protocol. The ScanNetV2 `fit` and `infer` commands here implement the P5 selector and calibration used in the full-split diagnostics.

## Environment and smoke test

Use Python 3.8 or later with NumPy and PyTorch. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rso3d --help
```

The smoke test uses synthetic arrays. The selector defaults to CPU. Use `--device cuda:0` for the optional GPU path.

## Prepare inputs

Use one `.npz` archive per sample, with a unique numeric filename stem for SUN RGB-D or a unique native frame identifier for ScanNetV2. The loader sorts samples by these identifiers. Use a disjoint fitting set and held-out base-class training calibration set. Do not put held-out validation labels in the inference files. For ScanNetV2, separate fit and calibration by physical room.

| Array | Format |
| --- | --- |
| `old_boxes`, `candidate_boxes` | `float32[M,7]`, `float32[N,7]`. Bottom-centred upright boxes `(x, y, z, dx, dy, dz, yaw)` in metres and radians. |
| `old_labels`, `class_ids` | `int64[M]`, `int64[N]`. Native class IDs. |
| `old_scores` | `float64[M]` or `float32[M]`. Preserve the frozen detector's score dtype and original row order. The SUN RGB-D paper runs used `float64`. |
| `source_ids` | `int64[N]`. Shared geometry identifier for the class hypotheses of one candidate. Each `(source_id, class_id)` pair is unique. |
| `features` | `float32[N,29]`. Ten upstream semantic/geometry features in `rso3d.selector.SEMANTIC_NAMES`, followed by nineteen surface fields in `rso3d.surface.FEATURE_NAMES`. |
| `train_gt_labels` | `int64[G]`. Base-class ground-truth labels, used only for fit and calibration. |
| `old_gt_ids`, `candidate_gt_ids` | `int64[M]`, `int64[N]`. Scene-local, same-class best ground-truth row for a native 3D IoU greater than 0.25, or `-1` if unmatched. Fit and calibration only. |

The SUN RGB-D vocabulary has 46 class IDs with base IDs `0–9`. The ScanNetV2 vocabulary has 60 native class IDs with base IDs `0, 1, 2, 4, 9, 11, 12, 17, 46, 59`. Use the dataset protocol's native vocabulary order. If surface features must be remeasured, provide existing hypothesis rows, measured camera-relative `xyz[N,3]` in metres, and aligned `rgb[N,3]` in an observations archive. An optional `camera_origin[3]` converts boxes from the corresponding global frame into the camera-relative frame used for surface ownership. The standalone surface kernel also accepts upright gravity-centred box7 rows or eight corners per box.

```bash
python -m rso3d measure --scene pool.npz --observations rgbd_points.npz --output measured.npz
python -m rso3d fit --dataset sunrgbd --fit prepared/fit --calibration prepared/calibration --output selector.pth
python -m rso3d infer --checkpoint selector.pth --scenes prepared/val --output predictions
```

Use `--dataset scannetv2` at fit time for native ScanNetV2 labels and calibration. Pass the complete evaluation split to an inference call because placement uses the reference scores across samples. Each output archive contains `boxes`, `labels`, `scores`, and `selected_rows`. Original rows remain at the start of each output. The selectors use AdamW at a learning rate of `3e-4`, batch size 32, a default of 40 epochs, and a cap of four additions per evaluation sample.

For the paper's surface remeasurement, set `measure --seed` to the integer SUN RGB-D scene ID. For a ScanNetV2 frame, use `int.from_bytes(hashlib.sha256(('RSO3D-ScanNet-frame-v1:' + sample_id).encode()).digest()[:4], 'little')`, where `sample_id` is its native frame identifier.

## Source lineage

`rso3d/surface.py` is the frozen cross-fitted surface implementation. `rso3d/selector.py` contains the training and inference primitives shared by the SUN RGB-D and ScanNetV2 study code. The policy modules preserve the two datasets' AP ordering, calibration grids, and score placement. `rso3d/pipeline.py` and `rso3d/__main__.py` provide the portable NPZ-based interface in place of the private experiment orchestration.
