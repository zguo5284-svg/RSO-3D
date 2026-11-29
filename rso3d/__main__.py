"""RSO-3D command line for prepared scene archives."""

import argparse
from pathlib import Path

import numpy as np

from . import checkpoint, pipeline
from .surface_variants import VariantSpec, recompute_scene


def _measure(args):
    with np.load(args.scene, allow_pickle=False) as data:
        scene = {key: data[key] for key in data.files}
    with np.load(args.observations, allow_pickle=False) as observations:
        relative = scene.copy()
        if 'camera_origin' in observations:
            origin = np.asarray(observations['camera_origin'], np.float32)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError('camera_origin must be a finite vector of length three')
            for key in ('old_boxes', 'candidate_boxes'):
                relative[key] = relative[key].copy()
                relative[key][:, :3] -= origin
        updated, _ = recompute_scene(relative, observations['xyz'], observations['rgb'],
                                     spec=VariantSpec(mode='baseline_rebuild'), seed=args.seed)
    scene['features'] = updated['features']
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **scene)


def _fit(args):
    fit_ids, fit = pipeline.load_scenes(args.fit, args.dataset, training=True)
    audit_ids, audit = pipeline.load_scenes(args.calibration, args.dataset, training=True)
    if set(fit_ids) & set(audit_ids):
        raise ValueError('Selector fit and calibration files must name disjoint scenes')
    if args.output.exists():
        raise FileExistsError(args.output)
    model, calibration = pipeline.fit_selector(fit, audit, audit_ids, args.dataset,
                                                epochs=args.epochs, seed=args.seed, device=args.device)
    checkpoint.save_checkpoint(args.output, {'model_state': model.state_dict(), 'dataset': args.dataset,
                                             'calibration': calibration, 'epochs': args.epochs, 'seed': args.seed})


def _infer(args):
    model, dataset, calibration = pipeline.restore_selector(args.checkpoint, device=args.device)
    ids, rows = pipeline.load_scenes(args.scenes, dataset)
    predictions = pipeline.append_detections(model, rows, ids, dataset, calibration)
    args.output.mkdir(parents=True, exist_ok=False)
    for sample, prediction in zip(ids, predictions):
        np.savez_compressed(args.output / f'{sample}.npz', **prediction)


def main():
    parser = argparse.ArgumentParser(prog='python -m rso3d', description=__doc__)
    commands = parser.add_subparsers(required=True)
    measure = commands.add_parser('measure', help='rebuild surface evidence on a fixed hypothesis pool')
    measure.add_argument('--scene', required=True, type=Path)
    measure.add_argument('--observations', required=True, type=Path)
    measure.add_argument('--seed', type=int, default=0)
    measure.set_defaults(run=_measure)

    fit = commands.add_parser('fit', help='train and calibrate the full selector')
    fit.add_argument('--dataset', required=True, choices=('sunrgbd', 'scannetv2'))
    fit.add_argument('--fit', required=True, type=Path)
    fit.add_argument('--calibration', required=True, type=Path)
    fit.add_argument('--epochs', type=int, default=40)
    fit.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    fit.add_argument('--device', default='cpu')
    fit.set_defaults(run=_fit)

    infer = commands.add_parser('infer', help='append novel detections over one complete input split')
    infer.add_argument('--checkpoint', required=True, type=Path)
    infer.add_argument('--scenes', required=True, type=Path)
    infer.add_argument('--device', default='cpu')
    infer.set_defaults(run=_infer)

    for command in (measure, fit, infer):
        command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
