"""Train the full selector on prepared base-class supervision and append novel detections."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import checkpoint, scannet_policy, selector, sun_policy


_INPUT_FIELDS = ('old_boxes', 'old_labels', 'old_scores', 'candidate_boxes',
                 'class_ids', 'source_ids', 'features')
_TRAIN_FIELDS = ('train_gt_labels', 'old_gt_ids', 'candidate_gt_ids')
_SETTINGS = {'probability_mode': 'reject', 'loss_mode': 'instance',
             'lambda_instance': .35, 'false_cost': 3., 'max_additions': 4, 'fp_budget': .25}
SUN_BASE = tuple(range(10))
SCAN_BASE = (0, 1, 2, 4, 9, 11, 12, 17, 46, 59)


def _digest(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def _policy(dataset, calibration_ids=()):
    if dataset == 'sunrgbd':
        return 46, None
    if dataset == 'scannetv2':
        context = scannet_policy.Context({
            'class_names': list(range(60)), 'base_class_ids': SCAN_BASE,
            'threshold_quantiles': sun_policy.POLICY_GRID,
            'coarse_threshold_quantiles': sun_policy.POLICY_GRID[:7],
            'sample_unit': 'single_frame', 'max_output_rows': None,
            'calibration_split_sha256': _digest(calibration_ids),
        })
        return 60, context
    raise ValueError('Choose sunrgbd or scannetv2')


def load_scenes(directory, dataset, *, training=False):
    """Load one numeric/string key per NPZ and preserve dataset-native sample order."""
    paths = list(Path(directory).glob('*.npz'))
    if not paths:
        raise ValueError(f'No scene archives in {directory}')
    convert = int if dataset == 'sunrgbd' else str
    pairs = sorted((convert(path.stem), path) for path in paths)
    if len({sid for sid, _ in pairs}) != len(pairs):
        raise ValueError('Scene identifiers must be unique')
    rows = []
    for _, path in pairs:
        with np.load(path, allow_pickle=False) as raw:
            needed = _INPUT_FIELDS + (_TRAIN_FIELDS if training else ())
            if not set(needed) <= set(raw.files):
                raise ValueError(f'Missing scene arrays in {path.name}')
            if not training and set(_TRAIN_FIELDS) & set(raw.files):
                raise ValueError('Inference scene packs cannot contain supervision arrays')
            rows.append({k: raw[k] for k in needed})
    return [sid for sid, _ in pairs], rows


def _validate(row, class_count, base_ids, training):
    original = len(row['old_labels'])
    proposed = len(row['class_ids'])
    for key, count in (('old_boxes', original), ('candidate_boxes', proposed)):
        a = row[key]
        if a.shape != (count, 7) or a.dtype != np.float32 or not np.isfinite(a).all() or (a[:, 3:6] <= 0).any():
            raise ValueError(f'{key} must contain finite float32 bottom-centred box7 rows with positive extents')
    for key, count in (('old_labels', original), ('class_ids', proposed), ('source_ids', proposed)):
        a = row[key]
        if a.shape != (count,) or a.dtype != np.int64 or (a < 0).any() or (key != 'source_ids' and (a >= class_count).any()):
            raise ValueError(f'Invalid {key}')
    if len(np.unique(np.stack((row['source_ids'], row['class_ids']), axis=1), axis=0)) != proposed:
        raise ValueError('Repeated source/class hypothesis')
    scores = row['old_scores']
    if scores.shape != (original,) or scores.dtype not in (np.float32, np.float64) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid native reference scores')
    feature = row['features']
    if feature.shape != (proposed, selector.FEATURE_DIM) or feature.dtype != np.float32 or not np.isfinite(feature).all():
        raise ValueError('Expected finite float32 29-column features')
    if not training:
        if set(_TRAIN_FIELDS) & set(row):
            raise ValueError('Inference must not use target annotations')
        return
    labels = row['train_gt_labels']
    if labels.ndim != 1 or labels.dtype != np.int64 or not np.isin(labels, base_ids).all():
        raise ValueError('Train/calibration annotations must contain only the dataset base-class IDs')
    for owner_key, label_key in (('old_gt_ids', 'old_labels'), ('candidate_gt_ids', 'class_ids')):
        owners = row[owner_key]
        target = row[label_key]
        if owners.shape != target.shape or owners.dtype != np.int64 or ((owners < -1) | (owners >= len(labels))).any():
            raise ValueError(f'Invalid {owner_key}')
        assigned = owners >= 0
        if not np.array_equal(labels[owners[assigned]], target[assigned]):
            raise ValueError(f'{owner_key} has a cross-class match')


def fit_selector(fit, audit, calibration_ids, dataset, *, epochs=40, seed=0, device='cpu'):
    """Return the learned P5 head and threshold placement from training-only scenes."""
    selector.require_torch()
    if epochs < 1 or not fit or not audit or len(audit) != len(calibration_ids):
        raise ValueError('Positive epochs and nonempty, aligned fit/calibration partitions are required')
    if len(set(calibration_ids)) != len(calibration_ids):
        raise ValueError('Calibration scene identifiers must be unique')
    class_count, context = _policy(dataset, calibration_ids)
    base_ids = SUN_BASE if context is None else SCAN_BASE
    for row in (*fit, *audit):
        _validate(row, class_count, base_ids, True)
    selector.setup_torch(seed)
    torch = selector.torch
    pooled = []
    for row in fit:
        keep = np.isin(row['class_ids'], base_ids)
        pooled.append((row['features'][keep], row['source_ids'][keep], selector.new_owners(row)[keep]))
    values = np.concatenate([value for value, _, _ in pooled], axis=0)
    positives = sum(np.count_nonzero(owner >= 0) for _, _, owner in pooled)
    if not 0 < positives < len(values):
        raise ValueError('Fit split needs both missed base-instance positives and negatives')
    center = values.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(values.std(0, dtype=np.float64), 1.e-4).astype(np.float32)
    model = selector.CompletionHead(center, scale, np.ones(selector.FEATURE_DIM, np.float32)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.e-4, weight_decay=1.e-4)
    positive_weight = torch.tensor(min(12., math.sqrt((len(values)-positives)/positives)),
                                   device=device, dtype=torch.float32)
    model.train()
    for epoch in range(1, epochs + 1):
        order = np.random.default_rng(20261118 + seed*100003 + epoch).permutation(len(pooled))
        for offset in range(0, len(order), 32):
            batch = [pooled[index] for index in order[offset:offset + 32]]
            loss = selector.train_batch(model, batch, device, positive_weight, _SETTINGS)
            if loss is None:
                continue
            if not torch.isfinite(loss).item():
                raise ValueError('Nonfinite supplemental selector loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    if not any(len(row['train_gt_labels']) for row in audit):
        raise ValueError('Calibration split needs base-class annotations')
    with torch.inference_mode():
        probs = [selector.probabilities(model, row['features'], row['source_ids'], 'reject') for row in audit]
    if context is not None:
        calibration = scannet_policy.calibrate(model, fit, audit, calibration_ids, _SETTINGS, context, model_p=probs)
    else:
        calibration = sun_policy.calibrate_probabilities(fit, audit, calibration_ids, _SETTINGS, None,
                                                         _digest(calibration_ids), probs)
    return model, calibration


def restore_selector(path, device='cpu'):
    artifact = checkpoint.load_checkpoint(path)
    state = artifact['model_state']
    model = selector.CompletionHead(state['center'], state['scale'], state['feature_mask']).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, artifact['dataset'], artifact['calibration']


def append_detections(model, rows, ids, dataset, calibration):
    """Run the whole evaluation split in one call to preserve global score placement."""
    if not rows or len(rows) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Inference input requires unique identifiers aligned to the scene list')
    class_count, context = _policy(dataset)
    base_ids = SUN_BASE if context is None else SCAN_BASE
    for row in rows:
        _validate(row, class_count, base_ids, False)
    with selector.torch.inference_mode():
        probs = [selector.probabilities(model, row['features'], row['source_ids'], 'reject') for row in rows]
    chosen_policy = calibration['selected']
    cutoff, placement = chosen_policy['cutoff'], chosen_policy['placement']
    quantiles = calibration['old_score_placement_quantiles']
    if context is None:
        ranks = np.asarray(ids, np.int64)
        chosen = [sun_policy.select(row, p, cutoff, False) for row, p in zip(rows, probs)]
        old_scores, old_classes, old_ranks = sun_policy.rows_from_scenes(rows, ranks)
    else:
        ranks = np.arange(len(rows), dtype=np.int64)
        chosen = [scannet_policy.select(row, p, cutoff, False, context) for row, p in zip(rows, probs)]
        old_scores, old_classes, old_ranks = scannet_policy.rows_from_samples(rows, ranks)
    additions = (np.concatenate([p[i] for p, i in zip(probs, chosen)]),
                 np.concatenate([row['class_ids'][i] for row, i in zip(rows, chosen)]),
                 np.repeat(ranks, [len(i) for i in chosen]))
    if context is None:
        kept, scores, _ = sun_policy.emit(old_scores, old_classes, old_ranks, additions, ranks,
                                         placement, quantiles, False)
    else:
        kept, scores, _ = scannet_policy.emit(old_scores, old_classes, old_ranks, additions, ranks,
                                             placement, quantiles, False, context)
    placed = np.full(len(additions[0]), np.nan, dtype=old_scores.dtype)
    placed[kept] = scores
    predictions, offset = [], 0
    for row, selected in zip(rows, chosen):
        emitted_scores = placed[offset:offset + len(selected)]
        valid = np.isfinite(emitted_scores)
        idx = selected[valid]
        predictions.append({'boxes': np.concatenate((row['old_boxes'], row['candidate_boxes'][idx])),
                            'labels': np.concatenate((row['old_labels'], row['class_ids'][idx])),
                            'scores': np.concatenate((row['old_scores'], emitted_scores[valid])),
                            'selected_rows': idx})
        offset += len(selected)
    return predictions
