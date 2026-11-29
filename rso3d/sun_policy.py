"""P5 SUN RGB-D admission, calibrated on held-out base-class training samples."""

import numpy as np

from .selector import bits_equal, require


CUTS = {'lower': (.60, .75), 'middle': (.80, .90), 'upper': (.94, .985)}
POLICY_GRID = (.85, .90, .94, .96, .975, .985, .995, .997, .999, .9995, .9999, 1.)


def native_AP_from_order(groups_in_order,gt_count):
    """Literal original area integration after a specified complete rank order."""
    groups=np.asarray(groups_in_order,np.int64);G=int(gt_count)
    if not G or not len(groups):return 0.
    tp=np.zeros(len(groups),np.float64);eligible=np.flatnonzero(groups>=0)
    if len(eligible):
        _,first=np.unique(groups[eligible],return_index=True);tp[eligible[first]]=1.
    cumulative=np.cumsum(tp);rec=cumulative/float(G)
    prec=cumulative/np.arange(1,len(tp)+1,dtype=np.float64)
    mrec=np.r_[0.,rec,1.];mpre=np.r_[0.,prec,0.]
    mpre=np.maximum.accumulate(mpre[::-1])[::-1]
    at=np.flatnonzero(mrec[1:]!=mrec[:-1])
    return float(np.float32(np.sum((mrec[at+1]-mrec[at])*mpre[at+1])))


def rows_from_scenes(scenes, ids, score_key='old_scores', label_key='old_labels'):
    dtypes = {row[score_key].dtype for row in scenes}
    require(len(dtypes) == 1, 'Every scene must use the same native score dtype')
    return (np.concatenate([row[score_key] for row in scenes]),
            np.concatenate([row[label_key] for row in scenes]),
            np.repeat(np.asarray(ids, np.int64), [len(row[label_key]) for row in scenes]))


def select(scene, values, cutoff, base_only, max_output_rows=None, max_additions=4):
    permit = scene['class_ids'] < 10 if base_only else scene['class_ids'] >= 10
    indices = np.flatnonzero(permit & (values >= cutoff))
    indices = indices[np.lexsort((indices, -values[indices]))]
    _, first = np.unique(scene['source_ids'][indices], return_index=True)
    available = max_additions if max_output_rows is None else min(max_additions, max(0, max_output_rows - len(scene['old_labels'])))
    return indices[np.sort(first)[:available]]


def merged_native_order(old_scores, old_scene, added_scores, added_scene):
    added_scores = np.asarray(added_scores, dtype=old_scores.dtype)
    flatten = np.argsort(np.r_[old_scene, added_scene], kind='stable')
    scores = np.r_[old_scores, added_scores]
    return flatten[np.argsort(-scores[flatten])]


def emit(old_scores, old_classes, old_scenes, additions, scene_ids, placement, quantiles,
         base_only, max_output_rows=None, max_additions=4):
    """Place only new rows, checking NumPy's actual native score dtype/order.

    Existing serialized rows and their score bits remain unchanged.  The
    official unstable score sort may permute old indices whose scores tie.
    Require the same sorted old score sequence, rather than the stronger
    old-index total order.  A suffix must still follow every original score.
    """
    scores, labels, scenes = additions
    require(old_scores.dtype in (np.dtype('float32'), np.dtype('float64')), 'Native score dtype changed')
    dtype = old_scores.dtype
    placed = np.full(len(scores), np.nan, dtype=dtype)
    modes, rejected, tied_index_changes = {}, {}, {}
    allowed = set(range(10) if base_only else range(10, 46))
    require(set(np.unique(labels)) <= allowed, 'Emission includes a forbidden class')
    old_order_by_class = {int(c): np.argsort(-old_scores[old_classes == c]) for c in np.unique(labels)}
    for c in np.unique(labels):
        old = np.flatnonzero(old_classes == c)
        active = np.flatnonzero(labels == c)
        if not len(old):
            rejected[str(int(c))] = 'no_old_score_coordinate'
            continue
        baseline = old_order_by_class[int(c)]
        bounds = quantiles.get(placement, [None] * 46)[int(c)] if placement is not None else None
        if bounds is not None:
            low, high = bounds
            if 0 < low < high <= 1:
                proposed = np.asarray(low + (high - low) * (.1 + .8 * scores[active]), dtype=dtype)
                order = merged_native_order(old_scores[old], old_scenes[old], proposed, scenes[active])
                kept_old = order[order < len(old)]
                if bits_equal(old_scores[old][kept_old], old_scores[old][baseline]):
                    placed[active] = proposed
                    modes[str(int(c))] = 'calibrated_' + str(placement)
                    if not np.array_equal(kept_old, baseline):
                        tied_index_changes[str(int(c))] = int(np.count_nonzero(kept_old != baseline))
                    continue
        minimum = old_scores[old].min()
        if minimum <= 0:
            rejected[str(int(c))] = 'nonpositive_native_score_floor'
            continue
        priority = np.lexsort((active, -scores[active]))
        tier = np.asarray(float(minimum) * (.25 + .5 *
                          (len(active) - np.arange(len(active), dtype=np.float64)) / (len(active) + 1.)), dtype=dtype)
        proposed = np.empty(len(active), dtype=dtype)
        proposed[priority] = tier
        if len(np.unique(proposed)) != len(active) or not ((proposed >= 0) & (proposed < minimum)).all():
            rejected[str(int(c))] = 'unrepresentable_unique_suffix'
            continue
        order = merged_native_order(old_scores[old], old_scenes[old], proposed, scenes[active])
        prefix = order[:len(old)]
        if ((prefix < len(old)).all()
                and bits_equal(old_scores[old][prefix], old_scores[old][baseline])):
            placed[active] = proposed
            modes[str(int(c))] = 'checked_suffix'
            if not np.array_equal(prefix, baseline):
                tied_index_changes[str(int(c))] = int(np.count_nonzero(prefix != baseline))
        else:
            rejected[str(int(c))] = 'native_old_score_sequence_changed'
    retained = np.flatnonzero(np.isfinite(placed))
    for sid in scene_ids:
        added = np.count_nonzero(scenes[retained] == sid)
        require(added <= max_additions, 'More than the registered row budget was admitted in one scene')
        if max_output_rows is not None:
            require(np.count_nonzero(old_scenes == sid) + added <= max_output_rows,
                    'Total cap would truncate immutable old predictions')
    return retained, placed[retained], {'native_score_dtype': str(dtype),
                                      'class_placement': modes, 'rejected_classes': rejected,
                                      'old_equal_score_index_permutations_allowed': True,
                                      'old_sorted_score_sequence_preserved_bitwise': True,
                                      'classes_with_equal_score_old_index_changes': tied_index_changes}


def trial(scenes, ids, pooled, model_p, cutoff, placement, quantiles, reference, cap, settings):
    selected = [select(row, value, cutoff, True, cap, settings['max_additions']) for row, value in zip(scenes, model_p)]
    scores = np.concatenate([p[ix] for p, ix in zip(model_p, selected)])
    labels = np.concatenate([row['class_ids'][ix] for row, ix in zip(scenes, selected)])
    scene_ids = np.repeat(np.asarray(ids, np.int64), [len(ix) for ix in selected])
    owners = np.concatenate([np.where(row['candidate_gt_ids'][ix] >= 0,
                            row['candidate_gt_ids'][ix] + sid * 10000, -1)
                            for row, ix, sid in zip(scenes, selected, ids)])
    old_scores, old_classes, old_scenes, old_gt, counts = pooled
    used, placed, _ = emit(old_scores, old_classes, old_scenes, (scores, labels, scene_ids),
                             ids, placement, quantiles, True, cap, settings['max_additions'])
    gains = []
    for c in range(10):
        old = np.flatnonzero(old_classes == c)
        active = np.flatnonzero(labels[used] == c)
        order = merged_native_order(old_scores[old], old_scenes[old], placed[active], scene_ids[used[active]])
        groups = np.r_[old_gt[old], owners[used[active]]][order]
        gains.append(native_AP_from_order(groups, int(counts[c])) - reference[c])
    hits = int(np.setdiff1d(owners[used][owners[used] >= 0], old_gt[old_gt >= 0]).size)
    return {'admitted': int(len(used)), 'unique_new_hits': hits,
            'new_false_positives': int(len(used) - hits),
            'native_macro_AP_gain_pp': float(100. * np.mean(np.asarray(gains)[counts > 0])),
            'cutoff': float(cutoff), 'placement': placement, 'all_reject': bool(len(used) == 0)}


def choose(trials, scene_count, settings):
    valid = [row for row in trials if row['new_false_positives'] <= settings['fp_budget'] * scene_count
             and row['native_macro_AP_gain_pp'] >= 0
             and (row['placement'] is None or row['native_macro_AP_gain_pp'] > 0)]
    require(valid, 'Even explicit abstention failed the unchanged calibration requirements')
    return max(valid, key=lambda row: (row['unique_new_hits'], row['native_macro_AP_gain_pp'],
                                      -row['new_false_positives'], row['placement'] is None))


def calibrate_probabilities(fit, audit, ids, settings, cap, calibration_sha, model_p):
    require(settings['max_additions'] == 4 and settings['fp_budget'] == .25,
              'The prospective shared policy fixes K4 and FP.25')
    old_p, old_c, _ = rows_from_scenes(fit, range(len(fit)))
    quantiles = {name: [np.quantile(old_p[old_c == c], bounds).tolist() if (old_c == c).any() else None
                        for c in range(46)] for name, bounds in CUTS.items()}
    old_scores, old_classes, old_scenes = rows_from_scenes(audit, ids)
    old_gt = np.concatenate([np.where(row['old_gt_ids'] >= 0, row['old_gt_ids'] + sid * 10000, -1)
                             for row, sid in zip(audit, ids)])
    counts = np.bincount(np.concatenate([row['train_gt_labels'] for row in audit]), minlength=10)
    require(counts.any(), 'No BASE labels in the fixed TRAIN calibration split')
    reference = [native_AP_from_order(old_gt[old_classes == c][np.argsort(-old_scores[old_classes == c])],
                                       int(counts[c])) for c in range(10)]
    eligible = np.concatenate([values[row['class_ids'] < 10] for values, row in zip(model_p, audit)])
    reject = float(np.nextafter(1., np.inf))
    thresholds = np.unique(np.r_[1., reject, np.quantile(eligible, POLICY_GRID) if len(eligible) else []])
    pooled = old_scores, old_classes, old_scenes, old_gt, counts
    trials = [trial(audit, ids, pooled, model_p, cutoff, placement, quantiles, reference, cap, settings)
              for cutoff in thresholds for placement in (None, *CUTS)]
    return {'selected': choose(trials, len(ids), settings), 'candidates': trials,
            'old_score_placement_quantiles': quantiles, 'calibration_scene_ids': list(ids),
            'calibration_split_sha256': calibration_sha, 'calibration_labels': 'TRAIN BASE only',
            'new_false_positives_per_scene_budget': .25, 'max_additions_per_scene': 4,
            'calibration_budget_is_empirical_under_class_shift': True,
            'official_validation_used_for_fit': False, 'shared_threshold_quantiles': list(POLICY_GRID),
            'explicit_abstention_threshold': reject,
            'protocol_revision': 'fine-tail SUN RGB-D calibration'}
