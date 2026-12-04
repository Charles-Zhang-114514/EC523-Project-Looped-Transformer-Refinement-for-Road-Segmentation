#!/usr/bin/env python3
"""Measure the original no-TTA e6 submission on the matched seed-523 stress set."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from analysis import evaluate_draft_tta as tta
from scripts import evaluate_refiner_focus as focus
from scripts import train_refiner as runner
from looproad.data.road_dataset import RoadDataset

HEAD = ROOT / 'runs/draft_head/A1-i/best.pt'
REFINER = ROOT / 'runs/exp/e6_convdraft_s0/best.pt'
ARCHIVE = ROOT / 'results/exp/e6_convdraft_s0/metrics.json'
TVS = ROOT / 'results/wave6/metrics.json'
STRESS_SHA256 = '5a0be892182b5d8c5156967919f2c519912f98d6747c22772299d032a65eb5ec'
KS = (1, 2, 4)
TOLERANCE = 1e-5


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def stress_identity():
    """Fail before loading models if the investigated stress identity changes."""
    manifest = focus.STRESS / 'manifest.json'
    if sha256(manifest) != STRESS_SHA256:
        raise ValueError('The single-seed wave6 stress dataset identity changed')
    rows = read_json(manifest)
    generation = read_json(focus.STRESS / 'generation.json')
    split = read_json(tta.SPLIT)
    expected = {d.lower() + '/' + Path(name).stem
                for d, names in split['Val-rep'].items() for name in names}
    if (generation['seed'] != 523
            or generation['images'] != 835 or len(rows) != 835
            or len({r['id'] for r in rows}) != 835
            or {r['id'] for r in rows} != expected
            or any(r['id'] != r['domain'] + '/' + Path(r['image']).stem for r in rows)):
        raise ValueError('The single-seed wave6 stress dataset identity changed')
    # The production wave6 reader additionally checks every image and label exists.
    checked = list(focus.stress_rows())
    if len(checked) != 835:
        raise ValueError('Expected all 835 checked stress image/label pairs')
    return dict(directory=focus.STRESS.relative_to(ROOT).as_posix(), seed=523,
                images=835, by_domain=dict(Counter(r[0] for r in checked)),
                manifest_sha256=sha256(manifest),
                generation_sha256=sha256(focus.STRESS / 'generation.json'),
                source_manifest_sha256=generation['source_sha256'],
                generator_sha256=generation['generator_sha256'],
                averaging='One seed (523); no averaging across stress seeds')


def provenance():
    paths = (HEAD, REFINER, ARCHIVE, TVS, tta.SPLIT)
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}
    # A worklog-only acceptance commit must not invalidate successful smoke.
    code = {p.relative_to(ROOT).as_posix(): sha256(p)
            for folder in ('analysis', 'scripts', 'src', 'tests')
            for p in sorted((ROOT / folder).rglob('*.py'))}
    qsub = ROOT / 'jobs/report_lb_check_e6.qsub'
    code[qsub.relative_to(ROOT).as_posix()] = sha256(qsub)
    official = Path(os.environ['EC523_STARTER_DIR'])
    return dict(input_sha256=hashes, stress=stress_identity(),
                code_sha256=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
                official_sha256={name: sha256(official / name) for name in ('metrics.py', 'common.py')},
                draft_tta='none', K=list(KS), threshold=.5,
                metric_workers=6, loader_workers=0)


def require_smoke(directory, identity):
    """hold_jid only orders jobs; require a zero shell exit AND matching evidence."""
    directory = Path(directory)
    if (directory / 'exit_status').read_text().strip() != '0':
        raise ValueError('Smoke shell did not record exit_status=0')
    report = read_json(directory / 'metrics.json')
    if (report.get('status') != 'SMOKE_COMPLETE'
            or report.get('limit_per_domain') != 2
            or not report.get('G', {}).get('passed')
            or not report.get('S', {}).get('passed')
            or directory.name != 'smoke_' + str(report.get('job_id'))
            or report.get('provenance') != identity):
        raise ValueError('Smoke completion/provenance does not match this full job')
    return dict(job_id=report['job_id'], exit_status=0,
                basis='Completed qsub shell exit marker and matching smoke metrics; not qacct')


class RowDataset(RoadDataset):
    """Keep the existing image normalization/label reader; change only its pairs."""
    def __init__(self, domain, rows):
        self.domain, self.split = domain, 'Val'
        self.pairs = [(image, label) for d, _, image, label in rows if d == domain]


def selected_rows(limit):
    clean = list(focus.clean_rows('Val-rep', limit))
    ids = {d.lower() + '/' + image.stem for d, _, image, _ in clean}
    stress = [row for row in focus.stress_rows() if row[1] in ids]
    if len(clean) != len(stress) or len(ids) != len(clean):
        raise ValueError('Clean/stress IDs must pair one-to-one')
    if not limit and len(clean) != 835:
        raise ValueError('Full Val-rep must contain 835 images')
    if limit and any(sum(row[0] == d for row in clean) != limit for d in runner.DOMAINS):
        raise ValueError('Smoke must contain two images per domain')
    return dict(clean=clean, stress=stress)


def evaluate_rows(encoder, head, model, rows, device):
    """Unchanged no-TTA inference and official Counts aggregation, no disk masks."""
    datasets = {d: RowDataset(d, rows) for d in runner.DOMAINS}
    started = time.perf_counter()
    with torch.no_grad():
        report = tta.evaluate(encoder, head, model, datasets, KS, device,
                              loader_workers=0, metric_workers=6, tta='none')
    groups = {d: {str(k): report['groups']['none'][d][str(k)] for k in KS}
              for d in tta.DOMAINS}
    for steps in groups.values():
        for step in steps.values():
            if not all(math.isfinite(step['scores'][key]) for key in tta.SCORE_KEYS):
                raise FloatingPointError('Nonfinite official evaluation score')
    return dict(images=len(report['images']),
                by_domain=dict(Counter(image['domain'] for image in report['images'])),
                groups=groups, wall_seconds=time.perf_counter() - started)


def gate(groups, expected, smoke=False):
    comparisons = []
    for k in map(str, KS):
        actual = groups['Overall'][k]['scores']['quality']
        reference = expected[k]['scores']['quality']
        if not math.isfinite(actual) or not math.isfinite(reference):
            raise FloatingPointError('Nonfinite gate input')
        comparisons.append(dict(K=int(k), actual=actual, reference=reference,
                                absolute_difference=abs(actual - reference)))
    maximum = max(row['absolute_difference'] for row in comparisons)
    return dict(passed=smoke or maximum <= TOLERANCE,
                basis='Workflow only; subset is not compared to full-set values' if smoke
                      else 'Clean Val-rep Overall A versus the archived original e6 submission',
                numerical_comparison_applied=not smoke, tolerance=TOLERANCE,
                comparisons=[] if smoke else comparisons,
                maximum_difference=None if smoke else maximum)


def components(groups, stress_groups, wrapped=True):
    def value(g, k):
        step = g['Overall'][str(k)]
        return step['scores']['quality'] if wrapped else step['quality']
    return dict(clean_K1=value(groups, 1), clean_K2=value(groups, 2),
                clean_K4=value(groups, 4), stress_K4=value(stress_groups, 4))


def lb(values):
    return (.2 * values['clean_K1'] + .2 * values['clean_K2']
            + .4 * values['clean_K4'] + .2 * values['stress_K4'])


def measure(evaluate, expected, tvs, smoke=False):
    clean = evaluate('clean')
    comparison = gate(clean['groups'], expected, smoke)
    result = dict(status='G_FAILED', G=comparison, clean=clean,
                  S=dict(passed=False, status='NOT_RUN'), comparison=None)
    print('G ' + json.dumps(comparison), flush=True)
    if not comparison['passed']:
        return result
    stress = evaluate('stress')
    result['S'] = dict(passed=True, **stress)
    result['status'] = 'SMOKE_COMPLETE' if smoke else 'REPORT_LB_CHECK_COMPLETE'
    if not smoke:
        a = components(clean['groups'], stress['groups'])
        b = components(tvs['evaluation_groups'], tvs['stress_groups'], wrapped=False)
        reference = tvs['Val_rep_LB']['Overall']
        if not math.isclose(lb(b), reference, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Existing TVS components do not match its archived LB')
        result['comparison'] = dict(a=dict(components=a, LB=lb(a), LB_times_100=100 * lb(a)),
                                    b=dict(components=b, LB=reference, LB_times_100=100 * reference),
                                    b_minus_a_points=100 * (reference - lb(a)),
                                    clean_component_basis='Recomputed clean scores after passing G')
    return result


def summary(report):
    lines = ['# Matched e6 s0 leaderboard-proxy check', '',
             '## Gate', '', f"G: {'PASS' if report['G']['passed'] else 'FAIL'}; {report['G']['basis']}.",
             f"Maximum absolute difference: {report['G']['maximum_difference']}; tolerance: {TOLERANCE}.",
             '', '## Measurement', '']
    if report['comparison'] is None:
        lines += ['Smoke is workflow-only; no full Val-rep LB or transfer estimate is reported.'
                  if report['status'] == 'SMOKE_COMPLETE' else 'Stress was not run because G failed.']
    else:
        lines += ['| Pipeline | Clean K1 A | Clean K2 A | Clean K4 A | Stress K4 A | LB x100 |',
                  '|---|---:|---:|---:|---:|---:|']
        for key, name in (('a', 'A1-i s0 (no TTA) + e6 s0'), ('b', 'A1-i s0 + D4 TTA + TVS s1')):
            row = report['comparison'][key]
            lines.append('| ' + name + ' | ' + ' | '.join(
                f'{value:.12f}' for value in (*row['components'].values(), row['LB_times_100'])) + ' |')
        delta = report['comparison']['b_minus_a_points']
        lines += ['', f'Observed (b) minus (a): {delta:.12f} points on Val-rep.',
                  'Observed public leaderboard difference: 42.42 - 42.21 = 0.21 points.',
                  'This is a measurement; no adoption decision rule or new selection is applied.']
    lines += ['', '## Sources and protocol', '',
              '- Clean gate: results/exp/e6_convdraft_s0/metrics.json -> evaluation.groups.Overall.',
              '- TVS values are copied unchanged from results/wave6/metrics.json -> runs.TVS_s1.',
              '- Stress: runs/stress/seed523/{manifest.json,generation.json}; single seed 523, 835 images.',
              '- Inference: evaluate_draft_tta.evaluate(tta="none"); original-view encoder + frozen draft + inference_steps.',
              '- Official image_counts are accumulated as Counts, then summarized; no per-image score averaging.',
              '- The reused evaluator also scores y0 in memory; the report retains only K1/K2/K4. No image, mask, probability or feature is saved.',
              '- Machine-readable groups, counts, hashes and smoke evidence are in metrics.json.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit-per-domain', type=int, choices=(2,), default=None,
                        help='Omit for full Val-rep; 2 is workflow-only smoke')
    parser.add_argument('--smoke-evidence', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    if (args.out_dir / 'metrics.json').exists() or (args.out_dir / 'summary.md').exists():
        parser.error('Refusing to overwrite a previous measurement')
    identity = provenance()
    smoke = args.limit_per_domain is not None
    if not smoke and args.smoke_evidence is None:
        parser.error('Full measurement requires --smoke-evidence from a successful smoke job')
    evidence = require_smoke(args.smoke_evidence, identity) if not smoke else None
    rows = selected_rows(args.limit_per_domain)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('Real-image inference requires the GPU qsub')
    device = torch.device('cuda')
    # Only this process loads models or creates CUDA tensors. Spawn workers only score NumPy masks.
    encoder, head, _ = runner.y0.load_frozen_probe(HEAD, device)
    model, epoch = tta.previous.shared.load_model(REFINER, device, sha256(tta.SPLIT))
    if getattr(model, 'detail_head', False) or getattr(model, 'delta_bound', None) is not None:
        raise ValueError('Expected the original e6 model structure')
    expected = read_json(ARCHIVE)['evaluation']['groups']['Overall']
    tvs = read_json(TVS)['runs']['TVS_s1']
    started = time.perf_counter()
    report = measure(lambda part: evaluate_rows(encoder, head, model, rows[part], device),
                     expected, tvs, smoke=smoke)
    report.update(provenance=identity, smoke_evidence=evidence,
                  job_id=os.environ.get('JOB_ID'), limit_per_domain=args.limit_per_domain,
                  git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  refiner_epoch=epoch, evaluation_seconds=time.perf_counter() - started)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / 'metrics.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    with (args.out_dir / 'summary.md').open('x') as stream:
        stream.write(summary(report))
    if not report['G']['passed']:
        raise SystemExit(1)
    print(report['status'], flush=True)


if __name__ == '__main__':
    main()
