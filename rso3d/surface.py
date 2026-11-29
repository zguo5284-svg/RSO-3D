"""Cross-fitted RGB-D surface ownership for supplemental SUN RGB-D boxes.

The two hypotheses have identical measured surfaces and old-instance
competitors. The alternative adds exactly one box. Each surface patch is
assigned to one object or background. Appearance prototypes are fitted
only on the support fold and compared on held-out spatial patches.
"""

from itertools import combinations

import numpy as np


FEATURE_NAMES = (
    'log_visible_patches', 'log_context_patches', 'mean_geometry_support',
    'max_old_aabb_iou', 'null_background_fraction', 'new_owner_fraction',
    'new_from_background_fraction', 'new_from_old_fraction',
    'heldout_gain_fold0', 'heldout_gain_fold1', 'heldout_mean_gain',
    'heldout_min_gain', 'heldout_gain_disagreement', 'both_folds_supported',
    'log_visible_fold0', 'log_visible_fold1', 'log_volume',
    'camera_distance_m', 'candidate_prior',
)
FEATURE_DIM = len(FEATURE_NAMES)
MIN_PATCHES_PER_FOLD = 2
MAX_OLD_OBJECTS = 48
DEPTH_TOLERANCE_M = .025
BACKGROUND_PRIOR = .30
ADDED_INSTANCE_COST = .025
_CORNER_TRIPLES = np.array(list(combinations(range(7), 3)))


def _obb_geometry(boxes):
    """Return box centre, local unit axes, half extent, and AABB."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        boxes = boxes.reshape((0, 7))
    if not np.isfinite(boxes).all():
        raise ValueError('Require finite OBB geometry')
    if boxes.ndim == 2 and boxes.shape[1] == 7:
        centre, half = boxes[:, :3], .5 * boxes[:, 3:6]
        cos_yaw, sin_yaw = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
        axes = np.zeros((len(boxes), 3, 3), dtype=np.float32)
        axes[:, 0, 0], axes[:, 0, 1] = cos_yaw, sin_yaw
        axes[:, 1, 0], axes[:, 1, 1] = -sin_yaw, cos_yaw
        axes[:, 2, 2] = 1.
    elif boxes.ndim == 3 and boxes.shape[1:] == (8, 3):
        centre = boxes.mean(axis=1)
        edges = boxes[:, 1:] - boxes[:, :1]
        lengths = np.linalg.norm(edges, axis=2)
        if np.any(lengths < 1e-6):
            raise ValueError('An OBB corner is duplicated')
        unit = edges / lengths[..., None]
        triples = unit[:, _CORNER_TRIPLES]
        gram = triples @ triples.transpose(0, 1, 3, 2)
        error = np.max(np.abs(gram - np.eye(3)), axis=(-1, -2))
        best = error.argmin(axis=1)
        if np.any(error[np.arange(len(boxes)), best] > .006):
            raise ValueError('The supplied corners do not define rectangular OBBs')
        selected = _CORNER_TRIPLES[best]
        axes = np.take_along_axis(unit, selected[..., None], axis=1)
        half = .5 * np.take_along_axis(lengths, selected, axis=1)
        local = (boxes - centre[:, None, :]) @ axes.transpose(0, 2, 1)
        if not np.allclose(np.abs(local), half[:, None, :], atol=.003, rtol=.01):
            raise ValueError('OBB corners and opposite-face distances disagree')
    else:
        raise ValueError('Use gravity-centred Depth box7 or eight corners per OBB')
    if np.any(half <= 0.):
        raise ValueError('OBB side lengths must be positive')
    radius = np.einsum('ij,ijk->ik', half, np.abs(axes))
    return centre, axes, half, centre - radius, centre + radius


def _prior_strength(values, size):
    if values is None:
        return np.full(size, .5, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or np.any((values < 0.) | (values > 1.))):
        raise ValueError('Require one finite prior probability in [0,1] per box')
    return values


def _patches(points, rgb, size, max_points, seed):
    points, rgb = np.asarray(points, np.float32), np.asarray(rgb)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape != rgb.shape:
        raise ValueError('Require corresponding measured XYZ and RGB rows')
    if rgb.dtype == np.uint8:
        rgb = rgb.astype(np.float32) / 255.
    else:
        rgb = rgb.astype(np.float32)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(rgb).all(axis=1)
    if valid.any() and np.any((rgb[valid] < 0.) | (rgb[valid] > 1.)):
        raise ValueError('RGB must be uint8 or floating point in [0,1]')
    indices = np.flatnonzero(valid)
    if len(indices) > max_points:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(indices, max_points, replace=False))
    xyz, colors = points[indices], rgb[indices]
    grid = np.floor(xyz / size).astype(np.int64)
    keys, inv, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)

    def average(values):
        return np.stack([
            np.bincount(inv, weights=values[:, j], minlength=len(keys)) / counts
            for j in range(values.shape[1])
        ], axis=1).astype(np.float32)

    # Neighbouring voxels within one 12 cm world block stay in the same
    # fold. These folds are spatial holdouts, not independent observations.
    split = ((keys // 2).sum(axis=1) + seed) % 2
    return average(xyz), average(colors), np.sqrt(counts).astype(np.float32), split


def _support(xyz, centre, axes, half):
    # Elementwise projection avoids a multithreaded BLAS call per small OBB.
    delta = xyz - centre
    local = np.column_stack([np.sum(delta * axis, axis=1) for axis in axes])
    local /= half + DEPTH_TOLERANCE_M
    inside = (np.abs(local) <= 1.).all(axis=1)
    result = np.zeros(len(xyz), np.float32)
    result[inside] = np.exp(-.5 * np.square(local[inside]).sum(axis=1))
    return result


def _fit_and_assign(prior, rgb, mass, fit, held):
    """Fit appearance on support patches, assign one owner on held-out patches."""
    owners = prior[fit].argmax(axis=1)
    weights = mass[fit]
    num_boxes = prior.shape[1]
    count = np.bincount(owners, minlength=num_boxes)
    totals = np.bincount(owners, weights=weights, minlength=num_boxes)
    weighted_colors = np.stack([
        np.bincount(owners, weights=rgb[fit, channel] * weights, minlength=num_boxes)
        for channel in range(3)
    ], axis=1)
    prototypes = weighted_colors / np.maximum(totals[:, None], 1.e-6)
    if not count[0]:
        # The background is always admissible, even when support patches
        # initially fall in old geometry. Its prototype remains fit-only.
        prototypes[0] = np.average(rgb[fit], axis=0, weights=weights)
    allowed = prior[held] > 0.
    allowed[:, 1:] &= count[None, 1:] >= MIN_PATCHES_PER_FOLD
    loss = -np.log(np.maximum(prior[held], 1.e-12))
    delta = (rgb[held, None, :] - prototypes[None, :, :]) / .25
    # Robust RGB error keeps a single highlight from controlling ownership.
    loss = loss + (np.sqrt(1. + np.square(delta)) - 1.).sum(axis=2)
    loss[~allowed] = np.inf
    assigned = loss.argmin(axis=1)
    return loss[np.arange(len(assigned)), assigned], assigned


def residual_surface_features(points_xyz, point_rgb, old_corners, candidate_corners,
                              candidate_semantics=None, old_semantics=None, *,
                              patch_size=.06, max_points=24000, seed=0):
    """Compute a fixed feature row per supplemental candidate in input order.

    XYZ and OBBs share SUN's upright Depth coordinate gauge, in metres.
    Despite the argument names, either OBB corners or gravity-centred box7
    is accepted. Supply only exact depth returns, and their aligned colours.
    The optional priors describe class/geometry confidence per candidate.
    No GT, class identifiers, or validation statistics enter this function.
    An unsupported candidate has `both_folds_supported == 0`.
    """
    if not np.isfinite(patch_size) or patch_size <= 0. or max_points < 4 or seed < 0:
        raise ValueError('Invalid spatial fold or sampling configuration')
    old = _obb_geometry(old_corners)
    candidates = _obb_geometry(candidate_corners)
    old_prob = _prior_strength(old_semantics, len(old[0]))
    candidate_prob = _prior_strength(candidate_semantics, len(candidates[0]))
    features = np.zeros((len(candidates[0]), FEATURE_DIM), dtype=np.float32)
    if not len(features):
        return features
    xyz, rgb, mass, folds = _patches(points_xyz, point_rgb, patch_size, max_points, seed)
    order = np.argsort(-old_prob, kind='stable')
    # Each original geometry competes once, even when the parent emits
    # its same box for several text classes.
    identity = np.concatenate((old[0], old[1].reshape(-1, 9), old[2]), axis=1)
    _, unique = np.unique(identity[order], axis=0, return_index=True)
    order = order[np.sort(unique)]
    for i, (centre, axes, half, lo, hi) in enumerate(zip(*candidates)):
        proximity = np.maximum(.10, .25 * (hi - lo))
        halo_lo, halo_hi = lo - proximity, hi + proximity
        take = np.flatnonzero(((xyz >= halo_lo) & (xyz <= halo_hi)).all(axis=1))
        volume = np.prod(2. * half)
        features[i, 16:] = (np.log(volume), np.linalg.norm(centre), candidate_prob[i])
        if not len(take):
            continue
        local = xyz[take]
        support = _support(local, centre, axes, half)
        inside = support > 0.
        split = folds[take]
        count = np.bincount(split[inside], minlength=2)
        features[i, [0, 1, 2, 14, 15]] = (
            np.log1p(inside.sum()), np.log1p(len(take)),
            support[inside].mean() if inside.any() else 0.,
            np.log1p(count[0]), np.log1p(count[1]),
        )
        competitors = order[((old[3][order] <= halo_hi) & (old[4][order] >= halo_lo)).all(axis=1)][:MAX_OLD_OBJECTS]
        if len(competitors):
            box_lo, box_hi = old[3][competitors], old[4][competitors]
            intersection = np.maximum(np.minimum(hi, box_hi) - np.maximum(lo, box_lo), 0.).prod(axis=1)
            union = (hi - lo).prod() + (box_hi - box_lo).prod(axis=1) - intersection
            features[i, 3] = np.max(intersection / union)
        if (count < MIN_PATCHES_PER_FOLD).any():
            continue
        null_columns = [np.full(len(take), BACKGROUND_PRIOR, dtype=np.float32)]
        for j in competitors:
            prior = _support(local, old[0][j], old[1][j], old[2][j])
            if prior.any():
                null_columns.append((.55 + .45 * old_prob[j]) * prior)
        null = np.column_stack(null_columns)
        added = (.55 + .45 * candidate_prob[i]) * support
        alt = np.column_stack((null, added))
        new_index = alt.shape[1] - 1
        gains = np.empty(2, np.float32)
        totals = np.zeros(4, dtype=np.float64)
        claimed_mass = 0.
        for k in range(2):
            held = split == k
            fit = ~held
            left, original_owner = _fit_and_assign(null, rgb[take], mass[take], fit, held)
            right, alternative_owner = _fit_and_assign(alt, rgb[take], mass[take], fit, held)
            held_mass = mass[take][held]
            gains[k] = np.average(left - right, weights=held_mass) - ADDED_INSTANCE_COST
            candidate_area = inside[held]
            background = original_owner == 0
            gained = alternative_owner == new_index
            totals += [
                held_mass[background & candidate_area].sum(), held_mass[gained].sum(),
                held_mass[gained & background].sum(), held_mass[gained & ~background].sum(),
            ]
            claimed_mass += held_mass[candidate_area].sum()
        features[i, 4:8] = totals / max(claimed_mass, 1.e-6)
        features[i, 8:14] = (*gains, gains.mean(), gains.min(), abs(gains[0] - gains[1]), 1.)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite cross-fitted RGB-D candidate evidence')
    return features
