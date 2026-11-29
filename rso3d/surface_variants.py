"""Recompute surface evidence over an existing candidate hypothesis pool."""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np

from . import surface as core


SEMANTIC_DIM = 10
TOTAL_DIM = SEMANTIC_DIM + core.FEATURE_DIM
SURFACE_SLICE = slice(SEMANTIC_DIM + 4, SEMANTIC_DIM + 14)
BASE_SURFACE_SLICE = slice(4, 14)
SURFACE_COLUMNS = tuple(range(SURFACE_SLICE.start, SURFACE_SLICE.stop))
FROZEN_COLUMNS = tuple(i for i in range(TOTAL_DIM) if i not in SURFACE_COLUMNS)
MODES = ("crossfit", "insample", "no_old", "baseline_rebuild")


@dataclass(frozen=True)
class VariantSpec:
    mode: str = "crossfit"
    patch_size: float = .06
    instance_cost: float = .025
    keep_fraction: float = 1.
    depth_noise_std_m: float = 0.
    max_points: int = 24000
    count_match: bool = False

    def validate(self):
        if self.mode not in MODES:
            raise ValueError("Unknown measurement mode")
        if not np.isfinite(self.patch_size) or self.patch_size <= 0:
            raise ValueError("patch_size must be positive and finite")
        if not np.isfinite(self.instance_cost) or self.instance_cost < 0:
            raise ValueError("instance_cost must be finite and nonnegative")
        if not np.isfinite(self.keep_fraction) or not 0 < self.keep_fraction <= 1:
            raise ValueError("keep_fraction must lie in (0,1]")
        if not np.isfinite(self.depth_noise_std_m) or self.depth_noise_std_m < 0:
            raise ValueError("depth_noise_std_m must be finite and nonnegative")
        if not isinstance(self.max_points, int) or self.max_points < 4:
            raise ValueError("max_points must be an integer >=4")
        if not isinstance(self.count_match, bool):
            raise ValueError("count_match must be boolean")
        if self.mode == 'baseline_rebuild' and (
                self.patch_size != .06 or self.instance_cost != .025
                or self.keep_fraction != 1. or self.depth_noise_std_m != 0.
                or self.count_match):
            raise ValueError('baseline_rebuild requires the authentic unperturbed P5 settings')
        return self


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rng(seed, stage):
    return np.random.default_rng(np.random.SeedSequence([int(seed), 20261126, stage]))


def observation_points(points_xyz, point_rgb, spec, seed, *, depth_m=None,
                       camera_forward=None):
    """Apply deterministic evidence-only perturbations to the P5 sample.

    The exact same <=24000 valid returns chosen by the original P5 sampler
    are fixed before removal/noise.  Retention subsets are nested for a fixed
    scene seed. Colors are copied with their measured XYZ rows.
    """
    spec.validate()
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    xyz = np.asarray(points_xyz, np.float32)
    rgb = np.asarray(point_rgb)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
        raise ValueError("Require aligned xyz[N,3] and rgb[N,3]")
    valid = np.isfinite(xyz).all(1) & np.isfinite(rgb).all(1)
    ids = np.flatnonzero(valid)
    if len(ids) > spec.max_points:
        ids = np.sort(np.random.default_rng(seed).choice(ids, spec.max_points, replace=False))
    baseline_count = len(ids)
    if spec.keep_fraction < 1:
        wanted = int(np.floor(len(ids) * spec.keep_fraction))
        selected = _rng(seed, 1).permutation(len(ids))[:wanted]
        ids = np.sort(ids[selected])
    out_xyz, out_rgb = xyz[ids].copy(), rgb[ids].copy()
    nonpositive = 0
    if spec.depth_noise_std_m:
        if depth_m is not None:
            depths = np.asarray(depth_m, np.float32)
            if depths.shape != (len(xyz),):
                raise ValueError("depth_m must have one original metric depth per XYZ")
            depths = depths[ids]
        elif camera_forward is not None:
            forward = np.asarray(camera_forward, np.float32)
            if (forward.shape != (3,) or not np.isfinite(forward).all()
                    or not np.isclose(np.linalg.norm(forward), 1., atol=1e-4)):
                raise ValueError("camera_forward must be a finite unit vector")
            depths = out_xyz @ forward
        else:
            raise ValueError("Metric depth noise requires depth_m or camera_forward")
        if not np.isfinite(depths).all() or np.any(depths <= 0):
            raise ValueError("Only finite positive camera depths may receive depth noise")
        # Generate on the fixed baseline sample, so different retention levels
        # have exactly the same noise draw on shared evidence rows.
        baseline_ids = np.flatnonzero(valid)
        if len(baseline_ids) > spec.max_points:
            baseline_ids = np.sort(np.random.default_rng(seed).choice(
                baseline_ids, spec.max_points, replace=False))
        noise = _rng(seed, 2).standard_normal(len(baseline_ids))
        noise = noise[np.searchsorted(baseline_ids, ids)] * spec.depth_noise_std_m
        perturbed = depths.astype(np.float64) + noise
        good = perturbed > 0
        nonpositive = int((~good).sum())
        out_xyz = (out_xyz[good] * (perturbed[good] / depths[good])[:, None]).astype(np.float32)
        out_rgb = out_rgb[good]
        ids = ids[good]
    return out_xyz, out_rgb, {
        "original_valid_points": int(valid.sum()), "baseline_sample_points": baseline_count,
        "retained_points": len(ids), "invalid_after_noise": nonpositive,
        "observation_indices_sha256": hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
        "noise_model": "Gaussian camera-depth perturbation along the original camera ray",
    }


def _matching_masks(split, inside, seed, candidate_index):
    """Equal-size folds, preserving two visible patches when P5 had them.

    This is an explicitly different paired protocol, used for BOTH modes.
    A1 and crossfit then fit/score the same number of patches per comparison.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261126, 3, candidate_index]))
    positions = [np.flatnonzero(split == k) for k in range(2)]
    count = min(map(len, positions))
    masks = []
    for pos in positions:
        visible = pos[inside[pos]]
        required = rng.permutation(visible)[:core.MIN_PATCHES_PER_FOLD]
        remaining = np.setdiff1d(pos, required, assume_unique=True)
        chosen = np.r_[required, rng.permutation(remaining)[:max(0, count-len(required))]]
        mask = np.zeros(len(split), bool)
        mask[chosen] = True
        masks.append(mask)
    return masks


def variant_surface_features(points_xyz, point_rgb, old_corners, candidate_corners,
                             candidate_semantics=None, old_semantics=None, *,
                             spec=VariantSpec(), seed=0, depth_m=None,
                             camera_forward=None):
    """Compute one geometric row per input candidate; never filter rows."""
    spec.validate()
    xyz_input, rgb_input, diagnostic = observation_points(
        points_xyz, point_rgb, spec, seed, depth_m=depth_m, camera_forward=camera_forward)
    old = core._obb_geometry(old_corners)
    candidates = core._obb_geometry(candidate_corners)
    old_prob = core._prior_strength(old_semantics, len(old[0]))
    candidate_prob = core._prior_strength(candidate_semantics, len(candidates[0]))
    features = np.zeros((len(candidates[0]), core.FEATURE_DIM), np.float32)
    diagnostic.update(candidate_count=len(features), unsupported_candidates=0,
                      count_matched=spec.count_match, fold_patch_counts=[], fit_held_counts=[])
    if not len(features):
        return features, diagnostic
    xyz, rgb, mass, folds = core._patches(
        xyz_input, rgb_input, spec.patch_size, spec.max_points, seed)
    order = np.argsort(-old_prob, kind='stable')
    identity = np.concatenate((old[0], old[1].reshape(-1, 9), old[2]), axis=1)
    _, unique = np.unique(identity[order], axis=0, return_index=True)
    order = order[np.sort(unique)]
    for i, (centre, axes, half, lo, hi) in enumerate(zip(*candidates)):
        proximity = np.maximum(.10, .25 * (hi-lo))
        halo_lo, halo_hi = lo-proximity, hi+proximity
        take = np.flatnonzero(((xyz >= halo_lo) & (xyz <= halo_hi)).all(1))
        features[i, 16:] = (np.log(np.prod(2.*half)), np.linalg.norm(centre), candidate_prob[i])
        if not len(take):
            diagnostic['unsupported_candidates'] += 1
            diagnostic['fold_patch_counts'].append([0, 0])
            diagnostic['fit_held_counts'].append([[0, 0], [0, 0]])
            continue
        local = xyz[take]
        support = core._support(local, centre, axes, half)
        inside = support > 0.
        split = folds[take]
        count = np.bincount(split[inside], minlength=2)
        features[i, [0, 1, 2, 14, 15]] = (
            np.log1p(inside.sum()), np.log1p(len(take)),
            support[inside].mean() if inside.any() else 0.,
            np.log1p(count[0]), np.log1p(count[1]),
        )
        competitors = order[((old[3][order] <= halo_hi)
                             & (old[4][order] >= halo_lo)).all(1)][:core.MAX_OLD_OBJECTS]
        if len(competitors):
            box_lo, box_hi = old[3][competitors], old[4][competitors]
            intersection = np.maximum(np.minimum(hi, box_hi)-np.maximum(lo, box_lo), 0.).prod(1)
            union = (hi-lo).prod() + (box_hi-box_lo).prod(1) - intersection
            features[i, 3] = np.max(intersection/union)
        if (count < core.MIN_PATCHES_PER_FOLD).any():
            diagnostic['unsupported_candidates'] += 1
            diagnostic['fold_patch_counts'].append([int((split == k).sum()) for k in range(2)])
            diagnostic['fit_held_counts'].append(None)
            continue
        null_columns = [np.full(len(take), core.BACKGROUND_PRIOR, np.float32)]
        if spec.mode != 'no_old':
            for j in competitors:
                prior = core._support(local, old[0][j], old[1][j], old[2][j])
                if prior.any():
                    null_columns.append((.55+.45*old_prob[j])*prior)
        null = np.column_stack(null_columns)
        added = (.55+.45*candidate_prob[i])*support
        alt = np.column_stack((null, added))
        new_index = alt.shape[1]-1
        masks = (_matching_masks(split, inside, seed, i) if spec.count_match
                 else [split == k for k in range(2)])
        diagnostic['fold_patch_counts'].append([int(mask.sum()) for mask in masks])
        diagnostic['fit_held_counts'].append([
            [int((masks[k] if spec.mode == 'insample' else masks[1-k]).sum()), int(masks[k].sum())]
            for k in range(2)])
        gains = np.empty(2, np.float32)
        totals, claimed_mass = np.zeros(4, np.float64), 0.
        for k in range(2):
            held = masks[k]
            fit = held if spec.mode == 'insample' else masks[1-k]
            left, original_owner = core._fit_and_assign(null, rgb[take], mass[take], fit, held)
            right, alternative_owner = core._fit_and_assign(alt, rgb[take], mass[take], fit, held)
            held_mass = mass[take][held]
            gains[k] = np.average(left-right, weights=held_mass)-spec.instance_cost
            candidate_area = inside[held]
            background, gained = original_owner == 0, alternative_owner == new_index
            totals += [held_mass[background & candidate_area].sum(), held_mass[gained].sum(),
                       held_mass[gained & background].sum(), held_mass[gained & ~background].sum()]
            claimed_mass += held_mass[candidate_area].sum()
        features[i, 4:8] = totals/max(claimed_mass, 1.e-6)
        features[i, 8:14] = (*gains, gains.mean(), gains.min(), abs(gains[0]-gains[1]), 1.)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite ablated surface evidence")
    return features, diagnostic


def _competitive_boxes(old_boxes, old_scores):
    # Exact implementation of prepare_residual_surface_sun.competitive_boxes;
    # use it without importing the preparation module's deployment machinery.
    centers = np.array(old_boxes, copy=True)
    centers[:, 2] += .5*centers[:, 5]
    _, inverse = np.unique(centers, axis=0, return_inverse=True)
    order = np.argsort(-old_scores, kind='stable')
    _, first = np.unique(inverse.reshape(-1)[order], return_index=True)
    old = order[np.sort(first)[:48]]
    return centers[old], old_scores[old].astype(np.float32)


def recompute_scene(scene, points_xyz, point_rgb, *, spec=VariantSpec(), seed=0,
                    depth_m=None, camera_forward=None, require_p5_supported=True):
    """Remeasure evidence, preserving all frozen candidate rows and fields.

    baseline_rebuild is the sole mode updating the full 19-column geometric
    block; other modes replace only its ten ownership/evidence columns.

    ``candidate_boxes`` and ``old_boxes`` are the existing bottom-centred box7
    arrays.  Hypotheses sharing source_ids must share geometry and prior.  No
    scene GT fields are accessed. Any other fields, including precomputed
    training labels, are copied unchanged and never affect measurements.
    """
    spec.validate()
    required = ('features', 'candidate_boxes', 'source_ids', 'class_ids', 'old_boxes', 'old_scores')
    if any(key not in scene for key in required):
        raise ValueError('Missing required frozen scene arrays')
    feature = np.asarray(scene['features'])
    boxes, source = np.asarray(scene['candidate_boxes']), np.asarray(scene['source_ids'])
    classes = np.asarray(scene['class_ids'])
    if (feature.dtype != np.float32 or feature.ndim != 2 or feature.shape[1] != TOTAL_DIM
            or not np.isfinite(feature).all() or boxes.shape != (len(feature), 7)
            or source.shape != (len(feature),) or classes.shape != (len(feature),)):
        raise ValueError('Require finite float32 [N,29] features and aligned frozen box/source/class rows')
    if source.dtype.kind not in 'iu' or classes.dtype.kind not in 'iu':
        raise ValueError('source_ids and class_ids must be integer arrays')
    if require_p5_supported and np.any(feature[:, SEMANTIC_DIM+13] != 1.):
        raise ValueError('Common pool must contain the original P5 eligible hypotheses only')
    _, first = np.unique(source, return_index=True)
    first = np.sort(first)
    lookup = {int(source[row]): i for i, row in enumerate(first)}
    inverse = np.asarray([lookup[int(s)] for s in source], np.int64)
    for i, row in enumerate(first):
        same = inverse == i
        if (not np.array_equal(boxes[same], np.broadcast_to(boxes[row], boxes[same].shape))
                or not np.all(feature[same, 4] == feature[row, 4])
                or not np.all(feature[same, SEMANTIC_DIM:] == feature[row, SEMANTIC_DIM:])):
            raise ValueError('A frozen source ID has inconsistent box/prior/geometric features')
    centered = boxes[first].astype(np.float32, copy=True)
    centered[:, 2] += .5*centered[:, 5]
    old_boxes, old_scores = np.asarray(scene['old_boxes']), np.asarray(scene['old_scores'])
    if old_boxes.ndim != 2 or old_boxes.shape != (len(old_scores), 7) or old_scores.ndim != 1:
        raise ValueError('Require aligned old_boxes[M,7] and old_scores[M]')
    old_center, old_prior = _competitive_boxes(old_boxes, old_scores)
    geometric, diagnostic = variant_surface_features(
        points_xyz, point_rgb, old_center, centered,
        candidate_semantics=feature[first, 4], old_semantics=old_prior,
        spec=spec, seed=seed, depth_m=depth_m, camera_forward=camera_forward)
    result = {key: np.array(value, copy=True) for key, value in scene.items()}
    rebuilding = spec.mode == 'baseline_rebuild'
    changed = tuple(range(SEMANTIC_DIM, TOTAL_DIM)) if rebuilding else SURFACE_COLUMNS
    frozen = tuple(i for i in range(TOTAL_DIM) if i not in changed)
    if rebuilding:
        result['features'][:, SEMANTIC_DIM:] = geometric[inverse]
    else:
        result['features'][:, SURFACE_SLICE] = geometric[inverse, BASE_SURFACE_SLICE]
    if (not np.array_equal(result['features'][:, frozen], feature[:, frozen])
            or any(not np.array_equal(result[k], np.asarray(scene[k]))
                   for k in scene if k != 'features')):
        raise RuntimeError('Frozen candidate pool or non-surface arrays changed')
    diagnostic.update(
        hypothesis_count=len(feature), frozen_candidate_pool=True,
        no_candidate_filtering=True, altered_columns=list(changed),
        spec=asdict(spec), scene_seed=int(seed),
        original_core_sha256=_sha(Path(core.__file__)),
        uses_annotations=False,
    )
    return result, diagnostic
