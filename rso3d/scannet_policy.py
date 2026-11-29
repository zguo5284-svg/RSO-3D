"""Dataset-neutral admission and CoDA-native score/owner AP calibration.

Input/output rows keep native class IDs.  Sample ranks encode only the
declared order, not class identities or physical-scene labels.  CoDA converts
each score to Python float before np.argsort: all score sorting below is
therefore explicitly FP64, while serialized old/new scores keep native dtype.
"""
import numpy as np
from . import selector as A


class Context:
    def __init__(self, spec):
        self.spec = spec
        self.class_names = list(spec['class_names'])
        self.class_count = len(self.class_names)
        self.base_ids = np.asarray(spec['base_class_ids'], np.int64)
        self.novel_ids = np.asarray([i for i in range(self.class_count) if i not in set(self.base_ids)], np.int64)
        self.threshold_quantiles = tuple(spec['threshold_quantiles'])
        self.cuts = {'lower': (.60, .75), 'middle': (.80, .90), 'upper': (.94, .985)}
        self.max_output_rows = spec.get('max_output_rows')

    def mask(self, labels, base_only):
        return np.isin(labels, self.base_ids if base_only else self.novel_ids)


def native_AP_from_order(owners, gt_count):
    """CoDA eval_det.voc_ap(default continuous envelope), no FP32 rounding."""
    owners = np.asarray(owners, np.int64)
    A.require(owners.ndim == 1 and isinstance(gt_count, (int, np.integer)) and gt_count >= 0,
              'Invalid owner-order AP input')
    if not len(owners) or not gt_count:
        return 0.
    tp = np.zeros(len(owners), np.float64)
    active = np.flatnonzero(owners >= 0)
    if len(active):
        _, first = np.unique(owners[active], return_index=True)
        A.require(len(first) <= gt_count, 'Owner cardinality exceeds the declared GT population')
        tp[active[first]] = 1.
    cumulative = np.cumsum(tp)
    recall = cumulative / float(gt_count)
    precision = cumulative / np.maximum(np.arange(1, len(tp)+1, dtype=np.float64), np.finfo(np.float64).eps)
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes+1]-mrec[changes])*mpre[changes+1]))


def native_macro_AP(values):
    """Exact APCalculator macro arithmetic after fixed-class zero filling."""
    values = np.asarray(values, dtype=np.float32)
    A.require(values.ndim == 1 and len(values) and np.isfinite(values).all(), 'Invalid fixed-class AP values')
    return float(values.mean())


def rows_from_samples(samples, ranks=None):
    ranks = np.arange(len(samples), dtype=np.int64) if ranks is None else np.asarray(ranks, np.int64)
    A.require(len(samples) == len(ranks) and len({row['old_scores'].dtype for row in samples}) == 1,
              'Native score dtype or sample rank length differs')
    return (np.concatenate([row['old_scores'] for row in samples]),
            np.concatenate([row['old_labels'] for row in samples]),
            np.repeat(ranks, [len(row['old_labels']) for row in samples]))


def select(sample, values, cutoff, base_only, context, max_output_rows=None, max_additions=4):
    eligible = np.flatnonzero(context.mask(sample['class_ids'], base_only) & (values >= cutoff))
    eligible = eligible[np.lexsort((eligible, -values[eligible]))]
    _, first = np.unique(sample['source_ids'][eligible], return_index=True)
    available = max_additions if max_output_rows is None else min(max_additions, max(0, max_output_rows-len(sample['old_labels'])))
    return eligible[np.sort(first)[:available]]


def merged_native_order(old_scores, old_ranks, added_scores, added_ranks):
    native_new = np.asarray(added_scores, dtype=old_scores.dtype)
    flattened = np.argsort(np.r_[old_ranks, added_ranks], kind='stable')
    confidence = np.r_[old_scores, native_new].astype(np.float64)
    return flattened[np.argsort(-confidence[flattened])]


def emit(old_scores, old_classes, old_ranks, additions, ranks, placement, quantiles,
         base_only, context, max_output_rows=None, max_additions=4):
    scores, labels, sample_ranks = additions
    dtype = old_scores.dtype
    A.require(dtype in (np.dtype('float32'), np.dtype('float64')), 'Invalid native score dtype')
    A.require(context.mask(labels, base_only).all(), 'Forbidden class in supplemental emission')
    placed = np.full(len(scores), np.nan, dtype=dtype)
    modes, rejected, tied = {}, {}, {}
    for label in np.unique(labels):
        old = np.flatnonzero(old_classes == label)
        active = np.flatnonzero(labels == label)
        if not len(old):
            rejected[str(int(label))] = 'no_old_score_coordinate'
            continue
        baseline = np.argsort(-old_scores[old].astype(np.float64))
        bounds = quantiles.get(placement, [None]*context.class_count)[int(label)] if placement is not None else None
        if bounds is not None:
            low, high = bounds
            if 0 < low < high <= 1:
                proposed = np.asarray(low+(high-low)*(.1+.8*scores[active]), dtype=dtype)
                order = merged_native_order(old_scores[old], old_ranks[old], proposed, sample_ranks[active])
                kept = order[order < len(old)]
                if A.bits_equal(old_scores[old][kept], old_scores[old][baseline]):
                    placed[active] = proposed
                    modes[str(int(label))] = 'calibrated_'+str(placement)
                    if not np.array_equal(kept, baseline):
                        tied[str(int(label))] = int(np.count_nonzero(kept != baseline))
                    continue
        minimum = old_scores[old].min()
        if minimum <= 0:
            rejected[str(int(label))] = 'nonpositive_native_score_floor'
            continue
        priority = np.lexsort((active, -scores[active]))
        tier = np.asarray(float(minimum)*(.25+.5*(len(active)-np.arange(len(active), dtype=np.float64))/(len(active)+1.)), dtype=dtype)
        proposed = np.empty(len(active), dtype=dtype)
        proposed[priority] = tier
        if len(np.unique(proposed)) != len(active) or not ((proposed >= 0) & (proposed < minimum)).all():
            rejected[str(int(label))] = 'unrepresentable_unique_suffix'
            continue
        order = merged_native_order(old_scores[old], old_ranks[old], proposed, sample_ranks[active])
        prefix = order[:len(old)]
        if (prefix < len(old)).all() and A.bits_equal(old_scores[old][prefix], old_scores[old][baseline]):
            placed[active] = proposed
            modes[str(int(label))] = 'checked_suffix'
            if not np.array_equal(prefix, baseline):
                tied[str(int(label))] = int(np.count_nonzero(prefix != baseline))
        else:
            rejected[str(int(label))] = 'native_old_score_sequence_changed'
    retained = np.flatnonzero(np.isfinite(placed))
    for rank in ranks:
        added = int(np.count_nonzero(sample_ranks[retained] == rank))
        A.require(added <= max_additions, 'Registered per-sample append budget exceeded')
        if max_output_rows is not None:
            A.require(np.count_nonzero(old_ranks == rank)+added <= max_output_rows, 'Immutable old rows exceed the total cap')
    return retained, placed[retained], {'native_score_dtype': str(dtype), 'official_sort_dtype': 'float64',
                                      'class_placement': modes, 'rejected_classes': rejected,
                                      'old_equal_score_index_permutations_allowed': True,
                                      'old_sorted_score_sequence_preserved_bitwise': True,
                                      'classes_with_equal_score_old_index_changes': tied}


def calibration_inputs(samples, context):
    old_scores, old_classes, old_ranks = rows_from_samples(samples)
    stride = max([len(row['train_gt_labels']) for row in samples]+[0])+1
    old_gt = np.concatenate([np.where(row['old_gt_ids'] >= 0, row['old_gt_ids']+rank*stride, -1)
                             for rank, row in enumerate(samples)])
    counts = np.bincount(np.concatenate([row['train_gt_labels'] for row in samples]), minlength=context.class_count)
    reference = {int(c): native_AP_from_order(old_gt[old_classes == c][np.argsort(-old_scores[old_classes == c].astype(np.float64))],
                                              int(counts[c])) for c in context.base_ids}
    return (old_scores, old_classes, old_ranks, old_gt, counts, stride), reference


def trial(samples, pooled, model_p, cutoff, placement, quantiles, reference, context,
          max_additions=4, selector=None):
    choose = select if selector is None else selector
    selected = [choose(row, p, cutoff, True, context, context.max_output_rows, max_additions)
                for row, p in zip(samples, model_p)]
    scores = np.concatenate([p[ix] for p, ix in zip(model_p, selected)])
    labels = np.concatenate([row['class_ids'][ix] for row, ix in zip(samples, selected)])
    ranks = np.repeat(np.arange(len(samples)), [len(ix) for ix in selected])
    old_scores, old_classes, old_ranks, old_gt, counts, stride = pooled
    owners = np.concatenate([np.where(row['candidate_gt_ids'][ix] >= 0, row['candidate_gt_ids'][ix]+rank*stride, -1)
                             for rank, (row, ix) in enumerate(zip(samples, selected))])
    used, placed, _ = emit(old_scores, old_classes, old_ranks, (scores, labels, ranks), np.arange(len(samples)),
                            placement, quantiles, True, context, context.max_output_rows, max_additions)
    after = []
    for c in context.base_ids:
        old, active = np.flatnonzero(old_classes == c), np.flatnonzero(labels[used] == c)
        order = merged_native_order(old_scores[old], old_ranks[old], placed[active], ranks[used[active]])
        groups = np.r_[old_gt[old], owners[used[active]]][order]
        after.append(native_AP_from_order(groups, int(counts[c])))
    hits = int(np.setdiff1d(owners[used][owners[used] >= 0], old_gt[old_gt >= 0]).size)
    return {'admitted': len(used), 'unique_new_hits': hits, 'new_false_positives': int(len(used)-hits),
            'native_macro_AP_gain_pp': 100.*(native_macro_AP(after)-native_macro_AP([reference[int(c)] for c in context.base_ids])),
            'cutoff': float(cutoff),
            'placement': placement, 'all_reject': not bool(len(used))}


def calibrate_policies(model, fit, audit, calibration_ids, settings, context, *, model_p=None, selector=None):
    old_p, old_c, _ = rows_from_samples(fit)
    quantiles = {name: [np.quantile(old_p[old_c == c], bounds).tolist() if (old_c == c).any() else None
                        for c in range(context.class_count)] for name, bounds in context.cuts.items()}
    pooled, reference = calibration_inputs(audit, context)
    if model_p is None:
        with A.torch.inference_mode():
            model_p = [A.probabilities(model, row['features'], row['source_ids'], settings['probability_mode']) for row in audit]
    eligible = np.concatenate([p[context.mask(row['class_ids'], True)] for p, row in zip(model_p, audit)])
    coarse_grid = context.spec['coarse_threshold_quantiles']
    thresholds = np.unique(np.r_[1., np.nextafter(1., np.inf),
                                 np.quantile(eligible, context.threshold_quantiles) if len(eligible) else []])
    coarse_thresholds = np.unique(np.r_[1., np.nextafter(1., np.inf),
                                        np.quantile(eligible, coarse_grid) if len(eligible) else []])
    A.require(np.isin(coarse_thresholds, thresholds).all(), 'Coarse cutoffs must be a subset of primary trials')
    trials = [trial(audit, pooled, model_p, cutoff, placement, quantiles, reference, context,
                     settings['max_additions'], selector)
              for cutoff in thresholds for placement in (None, *context.cuts)]
    budget = settings['fp_budget']*len(audit)
    def result(rows, grid, name):
        valid = [row for row in rows if row['new_false_positives'] <= budget
                 and row['native_macro_AP_gain_pp'] >= 0
                 and (row['placement'] is None or row['native_macro_AP_gain_pp'] > 0)]
        A.require(valid, 'No valid explicit all-reject calibration policy')
        selected = max(valid, key=lambda row: (row['unique_new_hits'], row['native_macro_AP_gain_pp'],
                                              -row['new_false_positives'], row['placement'] is None))
        return {'selected': selected, 'candidates': rows, 'old_score_placement_quantiles': quantiles,
            'calibration_sample_ids': list(calibration_ids), 'calibration_split_sha256': context.spec['calibration_split_sha256'],
            'calibration_labels': 'TRAIN BASE only', 'base_class_ids': context.base_ids.tolist(),
            'fixed_macro_base_denominator': len(context.base_ids), 'zero_GT_policy': 'zero, fixed declared base denominator',
            'new_false_positives_per_sample_budget': settings['fp_budget'], 'false_positive_total_ceiling': budget,
            'max_additions_per_sample': settings['max_additions'], 'sample_unit': context.spec['sample_unit'],
            'calibration_budget_is_empirical_under_class_shift': True, 'official_validation_used_for_fit': False,
            'shared_threshold_quantiles': list(grid), 'calibration_policy': name,
            'explicit_abstention_threshold': float(np.nextafter(1., np.inf)),
            'official_score_sort_dtype': 'float64',
            'AP_precision': 'VOC continuous integration float64; per-class cast and macro mean float32'}
    coarse_trials = [row for row in trials if row['cutoff'] in set(coarse_thresholds)]
    return (result(trials, context.threshold_quantiles, 'primary'),
            result(coarse_trials, coarse_grid, 'coarse'))


def calibrate(model, fit, audit, calibration_ids, settings, context, **kwargs):
    return calibrate_policies(model, fit, audit, calibration_ids, settings, context, **kwargs)[0]
