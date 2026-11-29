import tempfile
import unittest
from pathlib import Path

import numpy as np

from rso3d import checkpoint, pipeline, scannet_policy, selector, sun_policy, surface


def scene(base, training):
    old = np.array([[1., 2., 0., 1., 1., 1., 0.], [2., 3., 0., 1., 1., 1., 0.]], np.float32)
    features = np.zeros((3, 29), np.float32)
    features[:, 0] = [1., .8, .2]
    result = dict(old_boxes=old, old_labels=np.array([base, 10], np.int64),
                  old_scores=np.array([.3, .7], np.float64),
                  candidate_boxes=np.repeat(old[:1], 3, axis=0),
                  features=features, class_ids=np.array([base, 10, base], np.int64),
                  source_ids=np.array([0, 0, 1], np.int64))
    if training:
        result.update(train_gt_labels=np.array([base, base], np.int64),
                      old_gt_ids=np.array([0, -1], np.int64),
                      candidate_gt_ids=np.array([1, -1, -1], np.int64))
    return result


class TestCore(unittest.TestCase):
    def test_surface_evidence(self):
        x, y = np.meshgrid(np.arange(.02, .48, .06), np.arange(.02, .48, .06))
        points = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size) * .2)).astype(np.float32)
        colors = np.tile(np.array([32, 130, 240], np.uint8), (len(points), 1))
        box = np.array([[.24, .24, .2, .54, .54, .3, 0.]], np.float32)
        result = surface.residual_surface_features(points, colors, np.empty((0, 7), np.float32), box)
        self.assertEqual(result.shape, (1, 19))
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result[0, surface.FEATURE_NAMES.index('both_folds_supported')], 1.)

    def test_reject_choice_and_scan_native_classes(self):
        logits = np.zeros(3)
        probabilities = selector.probabilities_numpy(logits, np.array([0, 0, 1]), 'reject')
        np.testing.assert_allclose(probabilities, [1/3, 1/3, 1/2])
        _, context = pipeline._policy('scannetv2')
        chosen = scannet_policy.select(scene(59, False), np.array([.8, .3, .1]), .2, True, context)
        self.assertEqual(chosen.tolist(), [0])
        self.assertEqual(context.base_ids.tolist(), [0, 1, 2, 4, 9, 11, 12, 17, 46, 59])

    def test_checked_suffix_preserves_parent_precision(self):
        scores = np.array([.7, .5], np.float64)
        labels = np.array([10, 10], np.int64)
        scene_ids = np.array([1, 2], np.int64)
        added = np.array([.2, .8]), np.array([10, 10]), np.array([2, 1])
        kept, placed, guard = sun_policy.emit(scores, labels, scene_ids, added, scene_ids, None, {}, False)
        np.testing.assert_array_equal(kept, [0, 1])
        self.assertTrue((placed < scores.min()).all())
        self.assertEqual(placed.dtype, scores.dtype)
        self.assertTrue(guard['old_sorted_score_sequence_preserved_bitwise'])

    @unittest.skipIf(selector.torch is None, 'PyTorch is required for selector training')
    def test_train_restore_infer_on_cpu(self):
        for dataset, base, sample_id in (('sunrgbd', 9, 3), ('scannetv2', 59, 'scene0000_00_0')):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                model, calibration = pipeline.fit_selector([scene(base, True)], [scene(base, True)],
                                                           [sample_id], dataset, epochs=1, device='cpu')
                path = Path(tmp) / 'selector.pth'
                checkpoint.save_checkpoint(path, {'model_state': model.state_dict(),
                                                 'dataset': dataset, 'calibration': calibration})
                restored, restored_dataset, policy = pipeline.restore_selector(path)
                row = scene(base, False)
                prediction = pipeline.append_detections(restored, [row], [sample_id], restored_dataset, policy)[0]
                np.testing.assert_array_equal(prediction['boxes'][:2], row['old_boxes'])
                np.testing.assert_array_equal(prediction['labels'][:2], row['old_labels'])
                self.assertTrue(selector.bits_equal(prediction['scores'][:2], row['old_scores']))


if __name__ == '__main__':
    unittest.main()
