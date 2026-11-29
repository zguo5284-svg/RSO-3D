"""P5 feature layout, supplemental head, reject choice, and structured loss."""

import os

import numpy as np

from .surface import FEATURE_NAMES as SURFACE_NAMES

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None


SEMANTIC_NAMES = (
    'cosine', 'relative_cosine', 'margin_against_best_other', 'vocabulary_softmax',
    'class_agnostic_proposal_confidence', 'measured_depth_fraction', 'log_range',
    'log_width', 'log_length', 'log_height',
)
FEATURE_NAMES = (*SEMANTIC_NAMES, *SURFACE_NAMES)
FEATURE_DIM = 29
EPOCHS, BATCH, FP_BUDGET = 40, 32, .25


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


_Module = nn.Module if nn is not None else object


def new_owners(scene):
    value = scene['candidate_gt_ids'].copy()
    value[np.isin(value, scene['old_gt_ids'][scene['old_gt_ids'] >= 0])] = -1
    return value


class CompletionHead(_Module):
    def __init__(self, center, scale, mask):
        require(torch is not None, 'PyTorch is required to train or infer the supplemental head')
        super().__init__()
        require(len(center) == len(scale) == len(mask) == FEATURE_DIM, 'Head architecture must remain29-wide')
        self.register_buffer('center', torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32))
        self.register_buffer('feature_mask', torch.as_tensor(mask, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(29, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features):
        value = ((features - self.center) / self.scale).clamp(-10, 10) * self.feature_mask
        return self.net(value).squeeze(-1)


def probabilities_numpy(logits, source_ids, mode):
    logits, source_ids = np.asarray(logits, np.float64), np.asarray(source_ids, np.int64)
    require(logits.ndim == 1 and source_ids.shape == logits.shape
            and np.isfinite(logits).all(), 'Invalid selector logits')
    if not len(logits):
        return np.empty(0, np.float64)
    require(mode in ('reject', 'no_reject', 'sigmoid'), 'Unknown probability mode')
    clipped = np.clip(logits, -15., 12.)
    if mode == 'sigmoid':
        return 1. / (1. + np.exp(-clipped))
    exp_score = np.exp(clipped)
    _, inverse = np.unique(source_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=exp_score)[inverse]
    return exp_score / (sums + (1. if mode == 'reject' else 0.))


def choice_probabilities(logits, valid, source, mode):
    exp_score = logits.clamp(-15., 12.).exp() * valid
    if mode == 'sigmoid':
        return logits.clamp(-15., 12.).sigmoid() * valid
    same = (source.unsqueeze(2) == source.unsqueeze(1)) & valid.unsqueeze(1)
    denominator = torch.bmm(same.to(logits.dtype), exp_score.unsqueeze(-1)).squeeze(-1)
    if mode == 'reject':
        denominator = denominator + 1.
    else:
        require(mode == 'no_reject', 'Unknown probability mode')
    return exp_score / denominator.clamp_min(1.e-20)


def objective_components(logits, valid, source, owner, positive_weight, loss_mode, probability_mode,
                         lambda_instance=.35, false_cost=3.):
    positive = (owner >= 0) & valid
    choice = choice_probabilities(logits, valid, source, probability_mode)
    same_owner = (owner.unsqueeze(2) == owner.unsqueeze(1)) & positive.unsqueeze(1)
    uncovered = torch.log1p(-choice.clamp(max=1. - 1.e-6))
    union_log = torch.bmm(same_owner.to(logits.dtype), uncovered.unsqueeze(-1)).squeeze(-1)
    union = -torch.expm1(union_log)
    repeat = same_owner.sum(-1).clamp_min(1)
    unique_gain = (union * positive / repeat).sum(-1)
    total = choice.sum(-1)
    false_redundant = (total - unique_gain).clamp_min(0.)
    point_positive = (choice * positive).sum(-1)
    point_negative = (choice * (valid & ~positive)).sum(-1)
    independent = nn.functional.binary_cross_entropy_with_logits(
        logits[valid], positive[valid].to(logits.dtype), pos_weight=positive_weight)
    if loss_mode == 'bce':
        structured = total * 0.
    elif loss_mode == 'instance':
        structured = lambda_instance * (false_cost * false_redundant - unique_gain)
    elif loss_mode == 'pointwise':
        structured = lambda_instance * (false_cost * point_negative - point_positive)
    elif loss_mode == 'no_false_penalty':
        structured = -lambda_instance * unique_gain
    else:
        raise ValueError('Unknown loss mode')
    return {'loss': independent + structured.mean(), 'bce': independent,
            'structured': structured.mean(), 'choice_p': choice, 'unique_gain': unique_gain,
            'false_redundant': false_redundant, 'point_positive': point_positive,
            'point_negative': point_negative}


def train_batch(model, scenes, device, positive_weight, arm_settings):
    width = max((len(row[0]) for row in scenes), default=0)
    if not width:
        return None
    feature = np.zeros((len(scenes), width, FEATURE_DIM), np.float32)
    valid = np.zeros((len(scenes), width), bool)
    source = np.full((len(scenes), width), -1, np.int64)
    owner = source.copy()
    for slot, (values, sources, owners) in enumerate(scenes):
        size = len(values)
        feature[slot, :size], source[slot, :size], owner[slot, :size] = values, sources, owners
        valid[slot, :size] = True
    features, valid, source, owner = [torch.from_numpy(v).to(device)
                                     for v in (feature, valid, source, owner)]
    return objective_components(model(features), valid, source, owner, positive_weight,
                                arm_settings['loss_mode'], arm_settings['probability_mode'],
                                arm_settings['lambda_instance'], arm_settings['false_cost'])['loss']


def probabilities(model, features, source_ids, mode):
    if not len(features):
        return np.empty(0, np.float64)
    logits = model(torch.from_numpy(features).to(model.center.device)).detach().cpu().numpy()
    return probabilities_numpy(logits, source_ids, mode)


def bits_equal(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return (left.dtype == right.dtype and left.shape == right.shape
            and np.array_equal(np.ascontiguousarray(left).view(np.uint8),
                               np.ascontiguousarray(right).view(np.uint8)))


def require_torch():
    require(torch is not None, 'PyTorch is unavailable in this Python environment')


def setup_torch(seed):
    require_torch()
    require(seed in (0, 1, 2), 'Only the predeclared seeds0/1/2 are allowed')
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
