"""Synthetic checks for the matched LB measurement; never load DINO or real images."""
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scripts import report_lb_check_e6 as check


def groups(value=.54):
    return {d: {str(k): {'counts': {}, 'scores': dict(quality=value, road_iou=.6,
                                                     cldice=.65, boundary_iou=.1)}
                for k in check.KS} for d in check.tta.DOMAINS}


def evaluation(value=.54):
    return dict(images=4, by_domain={'Urban': 2, 'Rural': 2}, groups=groups(value))


def tvs_reference():
    normal = {d: {k: v['scores'] for k, v in steps.items()} for d, steps in groups(.56).items()}
    return dict(evaluation_groups=normal, stress_groups=normal, Val_rep_LB={'Overall': .56})


class ReportLBCheckTests(unittest.TestCase):
    def test_gate_failure_prevents_stress_evaluation(self):
        calls = []
        def evaluate(part):
            calls.append(part)
            return evaluation(.55)
        report = check.measure(evaluate, groups()['Overall'], tvs_reference())
        self.assertEqual(calls, ['clean'])
        self.assertFalse(report['G']['passed'])
        self.assertEqual(report['S']['status'], 'NOT_RUN')
        self.assertIsNone(report['comparison'])

    def test_gate_tolerance_and_nonfinite_inputs(self):
        expected = groups()['Overall']
        self.assertTrue(check.gate(groups(.540009), expected)['passed'])
        self.assertFalse(check.gate(groups(.540011), expected)['passed'])
        with self.assertRaises(FloatingPointError):
            check.gate(groups(float('nan')), expected)

    def test_full_comparison_formula_and_summary_use_the_same_numbers(self):
        tvs = tvs_reference()
        before = copy.deepcopy(tvs)
        report = check.measure(lambda part: evaluation(.54 if part == 'clean' else .53),
                               groups()['Overall'], tvs)
        a = report['comparison']['a']
        self.assertAlmostEqual(a['LB'], .538)
        self.assertAlmostEqual(a['LB_times_100'], 53.8)
        self.assertAlmostEqual(report['comparison']['b_minus_a_points'], 2.2)
        self.assertIn('53.800000000000', check.summary(report))
        self.assertIn('2.200000000000 points', check.summary(report))
        self.assertEqual(tvs, before)

    def test_smoke_skips_numeric_gate_and_never_reports_full_lb(self):
        calls = []
        def evaluate(part):
            calls.append(part)
            return evaluation(.01)
        report = check.measure(evaluate, groups()['Overall'], tvs_reference(), smoke=True)
        self.assertEqual(calls, ['clean', 'stress'])
        self.assertTrue(report['G']['passed'])
        self.assertFalse(report['G']['numerical_comparison_applied'])
        self.assertIsNone(report['comparison'])
        self.assertEqual(report['status'], 'SMOKE_COMPLETE')

    def test_full_requires_successful_matching_smoke_not_just_hold_jid(self):
        identity = {'draft_tta': 'none', 'code_sha256': 'unchanged'}
        report = dict(status='SMOKE_COMPLETE', job_id='101', limit_per_domain=2,
                      G={'passed': True}, S={'passed': True}, provenance=identity)
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'smoke_101'
            directory.mkdir()
            (directory / 'metrics.json').write_text(json.dumps(report))
            (directory / 'exit_status').write_text('1\n')
            with self.assertRaisesRegex(ValueError, 'exit_status=0'):
                check.require_smoke(directory, identity)
            (directory / 'exit_status').write_text('0\n')
            self.assertEqual(check.require_smoke(directory, identity)['exit_status'], 0)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                check.require_smoke(directory, {'code_sha256': 'changed'})
            report['status'] = 'G_FAILED'
            (directory / 'metrics.json').write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                check.require_smoke(directory, identity)

    def test_no_tta_adapter_matches_existing_path_and_official_counts(self):
        """Two synthetic tiles, real official metrics, synchronous CPU-only pool."""
        from scripts import train_refiner as runner
        from looproad.models.refiner import LoopRefiner
        torch.set_num_threads(1)
        torch.manual_seed(43)
        encoder = torch.nn.Sequential(torch.nn.AvgPool2d(4), torch.nn.Conv2d(3, 8, 1)).eval()
        head = torch.nn.Sequential(torch.nn.Conv2d(8, 1, 1), torch.nn.Upsample(size=(8, 8))).eval()
        model = LoopRefiner(8, 16, 1, 4, patch=4, image_size=8).eval()
        torch.nn.init.normal_(model.output_head[-1].weight, std=.03)
        class Pool:
            def __init__(self, *args, initializer, initargs):
                initializer(*initargs)
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def apply_async(self, fn, args):
                return types.SimpleNamespace(get=lambda: fn(*args))
        datasets = {}
        for i, domain in enumerate(runner.DOMAINS):
            image = np.random.default_rng(i).random((3, 8, 8), dtype=np.float32)
            raw = np.where(image[0] > .5, 3, 1).astype(np.uint8)
            raw[0, 0] = 0
            datasets[domain] = [(image, (raw == 3).astype(np.float32), raw != 0, domain, raw)]
        context = types.SimpleNamespace(Pool=Pool)
        with patch.object(check.tta.mp, 'get_context', return_value=context):
            original = check.tta.evaluate(encoder, head, model, datasets, check.KS,
                                           torch.device('cpu'), 0, 6, 'none')
            with patch.object(check, 'RowDataset', side_effect=lambda d, rows: datasets[d]):
                actual = check.evaluate_rows(encoder, head, model, [], torch.device('cpu'))
        self.assertEqual(actual['images'], 2)
        self.assertEqual(actual['by_domain'], {'Urban': 1, 'Rural': 1})
        for domain in check.tta.DOMAINS:
            for k in map(str, check.KS):
                self.assertEqual(actual['groups'][domain][k], original['groups']['none'][domain][k])
        self.assertEqual(actual['groups']['Overall']['4']['counts']['valid'], 126)

    def test_reused_dataset_reader_is_exactly_the_existing_implementation(self):
        self.assertIs(check.RowDataset.__getitem__, check.RoadDataset.__getitem__)

    def test_stress_identity_refuses_a_changed_manifest(self):
        with patch.object(check, 'read_json', return_value={}), \
             patch.object(check, 'sha256', return_value='different'):
            with self.assertRaisesRegex(ValueError, 'stress dataset identity changed'):
                check.stress_identity()


if __name__ == '__main__':
    unittest.main()
