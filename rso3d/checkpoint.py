"""Tensor-only Torch archive with JSON metadata; never unsafe pickle loading.

PyTorch1.13's weights-only unpickler cannot read primitive BINFLOAT metadata.
All non-tensor structure is therefore stored in a JSON string.  Optimizer
tuples/integer keys, OrderedDict order/metadata and floating values round-trip
without changing scientific state.  Tensor dtype/value/storage are saved by
torch.save normally.  The outer archive contains only strings, dicts and
tensors, and is always read with weights_only=True.
"""
from collections import OrderedDict
import json
import math
import os
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

SCHEMA = 'rso_ablation.tensor_json_checkpoint.v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def encode(value, tensors):
    if torch is not None and torch.is_tensor(value):
        name = 'tensor_%06d' % len(tensors)
        tensors[name] = value
        return {'kind': 'tensor', 'name': name}
    if value is None or type(value) in (bool, int, str):
        return {'kind': 'scalar', 'value': value}
    if type(value) is float:
        require(math.isfinite(value), 'Nonfinite checkpoint scalar metadata')
        return {'kind': 'scalar', 'value': value}
    if isinstance(value, OrderedDict):
        result = {'kind': 'ordered_dict', 'items': [[encode(k, tensors), encode(v, tensors)] for k, v in value.items()]}
        if hasattr(value, '_metadata'):
            result['metadata'] = encode(value._metadata, tensors)
        return result
    if type(value) is dict:
        return {'kind': 'dict', 'items': [[encode(k, tensors), encode(v, tensors)] for k, v in value.items()]}
    if type(value) in (tuple, list):
        return {'kind': 'tuple' if type(value) is tuple else 'list', 'items': [encode(v, tensors) for v in value]}
    raise TypeError('Unsupported checkpoint metadata type: ' + type(value).__name__)


def decode(node, tensors, used):
    require(isinstance(node, dict) and isinstance(node.get('kind'), str), 'Invalid JSON checkpoint tree')
    kind = node['kind']
    if kind == 'tensor':
        name = node['name']
        require(name in tensors and name not in used, 'Unknown or repeated tensor reference')
        used.add(name)
        return tensors[name]
    if kind == 'scalar':
        value = node['value']
        require(value is None or type(value) in (bool, int, str, float), 'Invalid scalar JSON metadata')
        require(type(value) is not float or math.isfinite(value), 'Nonfinite JSON metadata')
        return value
    if kind in ('list', 'tuple'):
        values = [decode(v, tensors, used) for v in node['items']]
        return tuple(values) if kind == 'tuple' else values
    if kind in ('dict', 'ordered_dict'):
        value = OrderedDict() if kind == 'ordered_dict' else {}
        for key_node, value_node in node['items']:
            key = decode(key_node, tensors, used)
            require(type(key) in (int, str) and key not in value, 'Repeated or unsupported mapping key')
            value[key] = decode(value_node, tensors, used)
        if 'metadata' in node:
            require(kind == 'ordered_dict', 'Only OrderedDict can carry state-dict metadata')
            value._metadata = decode(node['metadata'], tensors, used)
        return value
    raise ValueError('Unknown JSON checkpoint node kind')


def archive(value):
    tensors = {}
    structure = encode(value, tensors)
    return {'schema_version': SCHEMA,
            'metadata_json': json.dumps(structure, ensure_ascii=False, separators=(',', ':'), allow_nan=False),
            'tensors': tensors}


def save_checkpoint(path, value):
    require(torch is not None, 'PyTorch is required for tensor checkpoint serialization')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.partial')
    torch.save(archive(value), pending, pickle_protocol=2)
    os.replace(pending, path)


def load_checkpoint(path, map_location='cpu'):
    require(torch is not None, 'PyTorch is required for tensor checkpoint loading')
    value = torch.load(Path(path), map_location=map_location, weights_only=True)
    require(type(value) is dict and value.get('schema_version') == SCHEMA
            and set(value) == {'schema_version', 'metadata_json', 'tensors'}, 'Wrong safe checkpoint archive schema')
    tensors = value['tensors']
    require(type(tensors) is dict and all(isinstance(k, str) and torch.is_tensor(v) for k, v in tensors.items()),
            'Archive tensor table contains another object type')
    structure = json.loads(value['metadata_json'], parse_constant=lambda text: (_ for _ in ()).throw(ValueError('Nonfinite JSON token')))
    used = set()
    decoded = decode(structure, tensors, used)
    require(used == set(tensors), 'Unreferenced tensor data in checkpoint')
    return decoded
