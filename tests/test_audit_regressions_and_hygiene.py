"""Regression tests for post-publication software audit fixes and repository hygiene."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_WITH_ARGPARSE = (
    'v4_anchored_baselines.py',
    'v4_context_baselines.py',
    'v4_diagnostics_report.py',
    'v4_evaluate_op3.py',
    'v4_evaluate_sciplex.py',
    'v4_seal.py',
    'v4c_validation_by_compound.py',
    'v5_baselines.py',
    'v5_diagnostics_report.py',
    'v5_evaluate.py',
    'v5_fit.py',
    'v5_seal.py',
    'v6_baselines.py',
    'v6_evaluate.py',
    'v6_fit.py',
    'v6_seal.py',
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tracked_files() -> list[str]:
    out = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True)
    return [line for line in out.splitlines() if line]


def test_no_private_paths_or_session_prompts_in_repository():
    """Every tracked file must be free of private workstation paths, account slugs, and session prompts."""
    # Construct patterns dynamically so this test file does not match its own literals.
    forbidden = [
        re.compile(r'/mnt/[a-zA-Z]/'),
        re.compile(r'Claude_' + r'pzs8'),
        re.compile(r'scratch-' + r'workspaces'),
        re.compile(r'App' + r'Data[/\\]'),
        re.compile(r'n\.' + r'sun\b', re.IGNORECASE),
        re.compile(r'/home/' + r'(?:ningyu|seedna[0-9]*)'),
        re.compile(r'ningyu' + r'sunny', re.IGNORECASE),
        re.compile(r'~/(?:venvs|kout)\b'),
        re.compile(r'\$HOME/' + r'kb\b'),
        re.compile(r'relayed by the ' + r'top session', re.IGNORECASE),
        re.compile(r'in progress in ' + r'another session', re.IGNORECASE),
        re.compile(r'Your approval for the ' + r'Kaggle jobs', re.IGNORECASE),
        re.compile(r'launched only after the ' + r'user approved', re.IGNORECASE),
    ]
    violations = []
    for rel in _tracked_files():
        path = ROOT / rel
        try:
            text = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for rx in forbidden:
                if rx.search(line):
                    violations.append(f'{rel}:{lineno}: matched {rx.pattern!r}')
    assert not violations, 'Private path or raw session prompt leak:\n' + '\n'.join(violations[:20])


def test_publication_manifest_and_integrity_receipt_match_tree():
    """manifests/publication_manifest.json and receipts/publication_integrity.json must match current bytes."""
    manifest = json.loads((ROOT / 'manifests/publication_manifest.json').read_text(encoding='utf-8'))
    counts = {}
    for entry in manifest['files']:
        path = ROOT / entry['path']
        assert path.is_file(), f"missing manifest file: {entry['path']}"
        actual = _sha256(path)
        assert actual == entry['public_sha256'], f"{entry['path']}: {actual} != {entry['public_sha256']}"
        if entry['status'] == 'unchanged':
            assert entry['original_sha256'] == entry['public_sha256'], entry['path']
        counts[entry['status']] = counts.get(entry['status'], 0) + 1
    for status, expected_count in manifest['summary'].items():
        assert counts.get(status, 0) == expected_count, f'summary.{status}: {counts.get(status, 0)} != {expected_count}'

    integrity = json.loads((ROOT / 'receipts/publication_integrity.json').read_text(encoding='utf-8'))
    assert integrity['checks']['private_identity_and_secret_pattern_scan_passed'] is True
    tracked = [rel for rel in _tracked_files() if rel != 'receipts/publication_integrity.json']
    assert set(integrity['sha256']) == set(tracked)
    assert integrity['file_count_excluding_this_receipt'] == len(tracked)
    total_bytes = 0
    for rel in tracked:
        path = ROOT / rel
        total_bytes += path.stat().st_size
        assert _sha256(path) == integrity['sha256'][rel], f'integrity sha256 mismatch: {rel}'
    assert integrity['total_bytes_excluding_this_receipt'] == total_bytes

    sanitized_count = 0
    for path in (ROOT / 'receipts').rglob('*.json'):
        if path.name == 'publication_integrity.json':
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and '_publication' in data:
            sanitized_count += 1
            orig = data['_publication'].get('original_sha256', '')
            assert re.fullmatch(r'[0-9a-f]{64}', orig), f'{path}: invalid original_sha256'
    assert integrity['sanitized_receipt_count'] == sanitized_count


def test_training_b1p_reference_handles_multi_plate_and_b1a_fallback():
    """Multi-plate training compounds average LOO plate means, and <5-compound plates fall back to B1a."""
    from drugperturb.v6 import prepare

    compounds = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6']
    rows = []
    deltas = []
    # Plate p1 and p2 each hold all 6 compounds (>=5 remaining after LOO); plate p3 holds only C1 and C2 (<5).
    for plate_idx, (plate, members) in enumerate([('p1', compounds), ('p2', compounds), ('p3', ['C1', 'C2'])]):
        for comp_idx, cid in enumerate(members):
            rows.append(dict(compound_id=cid, context_id='ctx', split='train',
                             replicate=f'{plate}_{cid}', plate=plate, vehicle_unit=f'{plate}_veh'))
            deltas.append([float(10 * (plate_idx + 1) + comp_idx), 1.0])
    pairs = pd.DataFrame(rows)
    delta_mat = np.asarray(deltas, dtype=float)
    _, loo, _ = prepare.leave_one_out_plate_means(pairs[['compound_id', 'context_id', 'replicate', 'plate']],
                                                  delta_mat, min_compounds=5)

    # First check pure multi-plate without thin plate p3 (C3..C6 sit on p1 and p2).
    keys = [(c, 'ctx') for c in compounds]
    grouped = pairs.groupby(['compound_id', 'context_id']).indices
    train_truth = {k: delta_mat[grouped[k]].mean(axis=0) for k in keys}
    levels = {'p1_veh': np.array([1.0, 0.5]), 'p2_veh': np.array([2.0, 0.5]), 'p3_veh': np.array([4.0, 0.5])}
    vbar = {'ctx': np.array([2.0, 0.5])}

    ref, info = prepare.training_b1p_reference(pairs, keys, train_truth, loo, levels, vbar)
    assert all(ref[k] is not None for k in keys), 'no key may be dropped when >=2 context training keys exist'
    # C3 sits on p1 and p2 only -> exact average of LOO means on p1 and p2, no B1a fallback.
    expected_c3 = 0.5 * (loo[('ctx', 'p1', 'C3')] + loo[('ctx', 'p2', 'C3')])
    assert np.allclose(ref[('C3', 'ctx')], expected_c3)
    assert ('C3', 'ctx') not in info['b1a_fallback_keys']
    # C1 and C2 also have a replicate on thin plate p3 -> 2 fallback replicates (one each).
    assert info['b1a_fallback_replicates'] == 2
    assert sorted(info['b1a_fallback_keys']) == [('C1', 'ctx'), ('C2', 'ctx')]
    loo_b1c_c1 = np.mean([train_truth[(c, 'ctx')] for c in compounds if c != 'C1'], axis=0)
    b1a_c1_p3 = loo_b1c_c1 + vbar['ctx'] - levels['p3_veh']
    expected_c1 = np.mean([loo[('ctx', 'p1', 'C1')], loo[('ctx', 'p2', 'C1')], b1a_c1_p3], axis=0)
    assert np.allclose(ref[('C1', 'ctx')], expected_c1)


def test_diagnostics_zero_reference_norm_and_v6_seal_fixes(tmp_path):
    """Zero-reference diagnostics return NaN without warning; v6_seal reconstructs full delta and guards None."""
    import warnings
    from drugperturb.v4 import diagnostics
    from drugperturb.v6 import endpoint

    pred = {('c1', 'ctx'): np.array([1.0, -1.0, 0.5]), ('c2', 'ctx'): np.array([-0.5, 0.5, -0.25])}
    truth = {('c1', 'ctx'): np.array([1.2, -0.8, 0.4]), ('c2', 'ctx'): np.array([-0.4, 0.6, -0.2])}
    zero_ref = {'ctx': np.zeros(3)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        summary = diagnostics.summarize(pred, truth, zero_ref, diagnostics.context_means(pred))
    assert not caught, f'unexpected runtime warnings: {caught}'
    assert np.isnan(summary['effect_size_ratio'])

    # Build a synthetic prepared + fit directory where:
    # 1) legacy fit .npz stores raw residual in train_contrast (train_contrast_in_delta_space omitted),
    # 2) one seed has None ("null") for residual_r, and
    # 3) each seed alone scores 0.50 on validation DE genes while the seed-averaged ensemble scores 1.0!
    prepared = tmp_path / 'prepared'
    fits_dir = tmp_path / 'out' / 'fits'
    (prepared / 'endpoint').mkdir(parents=True)
    fits_dir.mkdir(parents=True)

    train_keys = np.asarray(['T1|ctx', 'T2|ctx'])
    val_keys = np.asarray(['V1|ctx', 'V2|ctx'])
    test_keys = np.asarray(['X1|ctx'])
    b1p_shift = np.array([2.0, -2.0, 1.5, -1.5])
    train_ref = np.vstack([b1p_shift, b1p_shift])
    train_res = np.array([[0.1, -0.1, 0.2, -0.2], [-0.1, 0.1, -0.2, 0.2]])
    train_delta = train_ref + train_res
    val_delta = np.vstack([b1p_shift + np.array([0.2, -0.2, 0.1, -0.1]),
                           b1p_shift + np.array([-0.2, 0.2, -0.1, 0.1])])
    # Evaluation truth has positive signs [+1, +1] on DE genes [0, 1].
    val_eval = np.array([[1.0, 1.0, 0.01, -0.01], [1.0, 1.0, -0.01, 0.01]])

    np.savez_compressed(prepared / 'train_truth.npz', keys=train_keys, delta=train_delta)
    np.savez_compressed(prepared / 'validation_truth.npz', keys=val_keys, delta=val_delta,
                        delta_evaluation=val_eval, delta_selection=val_eval)
    np.savez_compressed(prepared / 'train_residual_targets.npz', keys=train_keys, residual=train_res,
                        reference=train_ref, fallback_keys=np.asarray([], dtype=str))
    all_keys = np.concatenate([train_keys, val_keys, test_keys])
    sel_delta = np.tile(np.array([[2.0, 1.5, 0.1, 0.05]]), (len(all_keys), 1))
    np.savez_compressed(prepared / 'endpoint' / 'de_sets.npz', keys=all_keys,
                        genes=endpoint.de_gene_sets(sel_delta, k=2).astype(np.int32),
                        selection_delta=sel_delta, responder=np.ones(len(all_keys), dtype=bool), k=2)
    (prepared / 'model_cells.npz').write_bytes(b'anchor')
    (prepared / 'queries.tsv').write_text('compound_id\tcontext_id\n', encoding='utf-8')

    protocol = yaml.safe_load((ROOT / 'configs/protocol_v6.yaml').read_text(encoding='utf-8'))
    protocol['training']['seeds'] = {'candidates': [42, 123]}
    proto_path = tmp_path / 'protocol.yaml'
    proto_path.write_text(yaml.safe_dump(protocol), encoding='utf-8')

    # Seed 42 predicts [+2, -1] on DE genes [0, 1] -> accuracy 0.50;
    # Seed 123 predicts [-1, +2] on DE genes [0, 1] -> accuracy 0.50;
    # Ensemble mean predicts [+0.5, +0.5] -> accuracy 1.00 (non-collapsed)!
    val_preds = {
        42: np.array([[2.0, -1.0, 0.5, -0.5], [2.0, -1.0, 0.5, -0.5]]),
        123: np.array([[-1.0, 2.0, 0.5, -0.5], [-1.0, 2.0, 0.5, -0.5]]),
    }
    for idx, seed in enumerate((42, 123)):
        arm = 'M2_pseudobulk_residual'
        raw_train = train_res * 0.5
        np.savez_compressed(
            fits_dir / f'{arm}_v6_s{seed}.npz',
            train_keys=train_keys, train_contrast=raw_train, train_anchored=raw_train, train_raw=raw_train,
            validation_keys=val_keys, validation_contrast=val_preds[seed],
            validation_anchored=val_preds[seed], validation_raw=val_preds[seed] - b1p_shift,
            test_keys=test_keys, test_contrast=np.zeros((1, 4)),
            test_anchored=np.zeros((1, 4)), test_raw=np.zeros((1, 4)),
        )
        rec = dict(
            name=f'{arm}_v6_s{seed}', analysis='v6', arm=arm, residual_target=True,
            engineering_smoke=False, test_outcomes_loaded=False, evaluation_half_test_delta_loaded=False,
             descriptor_scaling=dict(z_limit=1000.0, max_abs_z={'train': 1.0, 'validation': 1.0, 'test': 1.0},
                                     above_limit={'train': {}, 'validation': {}, 'test': {}}),
            validation_rmse=0.3,
            endpoint=dict(
                validation_direction_accuracy=0.50,
                validation_direction_accuracy_all_keys=0.50,
                b1p_direction_accuracy=0.75,
                split_noise_floor=0.80,
                residual_r=None if idx == 0 else 0.20,
                residual_share=0.50,
            ),
            latent={s: dict(basal_norm=1.0, drug_term_norm=0.2, drug_contrast_norm=0.1, latent_ratio=0.2)
                    for s in ('train', 'validation')},
        )
        (fits_dir / f'{arm}_v6_s{seed}.json').write_text(json.dumps(rec), encoding='utf-8')

    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    res = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/v6_seal.py'),
         '--fit-root', str(tmp_path / 'out'), '--prepared', str(prepared),
         '--output-root', str(tmp_path / 'sealed'), '--arms', 'M2_pseudobulk_residual',
         '--seeds', '42', '123', '--protocol', str(proto_path)],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    seal = json.loads((tmp_path / 'sealed/M2_pseudobulk_residual_v6_seal.json').read_text(encoding='utf-8'))
    # Reconstructed full-delta train prediction has |b1p_shift + 0.5*res| ~ 1.75, not |0.5*res| ~ 0.075.
    assert seal['seed_averaged']['train']['mean_abs_pred'] > 1.5
    assert seal['seed_averaged_residual']['train']['mean_abs_pred'] < 0.2
    # None in seed 42 residual_r was ignored cleanly instead of crashing, leaving seed 123's 0.20.
    assert seal['endpoint']['residual_r'] == pytest.approx(0.20)
    # Ensemble validation direction accuracy is 1.0 (while per-seed mean is 0.50), so non_collapse passes!
    assert seal['mean_seed_validation_direction_accuracy'] == pytest.approx(0.50)
    assert seal['endpoint']['validation_direction_accuracy'] == pytest.approx(1.0)
    assert seal['non_collapse']['non_collapsed'] is True


def test_multishard_v5_and_v6_evaluators_and_protocol_alignment(tmp_path_factory):
    """Multi-part extraction works end-to-end in v5_evaluate and v6_evaluate, with all v6 protocol checks."""
    pytest.importorskip('rdkit')
    pytest.importorskip('sklearn')
    from test_v5_pipeline import make_dataset
    from test_v5_evaluate import measured_test_deltas, seal_arms
    from test_v6_pipeline import CELLS
    from test_v6_evaluate import seal_synthetic_arms, switch_gates_on

    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PYTHONDONTWRITEBYTECODE'] = '1'

    def run_no_pythonpath(script, *args, check=True):
        res = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)],
                             cwd=ROOT, env=env, capture_output=True, text=True)
        if check:
            assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
        return res

    # 1. Multi-shard v5 evaluation (2 extraction parts: 0..2 and 2..3).
    v5_root = tmp_path_factory.mktemp('v5multi') / 'd'
    make_dataset(v5_root)
    for start, stop in [(0, 2), (2, 3)]:
        run_no_pythonpath('v5_extract.py', '--obs', v5_root / 'obs_metadata.parquet',
                          '--gene-metadata', v5_root / 'gene_metadata.parquet',
                          '--shard-dir', v5_root / 'shards', '--output-root', v5_root / 'extraction',
                          '--shard-start', start, '--shard-stop', stop,
                          '--manifests', v5_root / 'manifests', '--protocol', v5_root / 'protocol.yaml')
    run_no_pythonpath('v5_prepare.py', '--extraction-root', v5_root / 'extraction',
                      '--output-root', v5_root / 'prepared',
                      '--manifests', v5_root / 'manifests', '--protocol', v5_root / 'protocol.yaml')
    run_no_pythonpath('v5_baselines.py', '--prepared', v5_root / 'prepared',
                      '--output-root', v5_root / 'sealed',
                      '--manifests', v5_root / 'manifests', '--protocol', v5_root / 'protocol.yaml')
    v5_gated = switch_gates_on(v5_root / 'prepared', v5_root / 'prepared_gated')
    # Compute truth across merged parts via v5_prepare's own prepared outputs:
    with np.load(v5_root / 'sealed/baselines_v5_predictions.npz') as z:
        comps = {'B1a': {tuple(k.split('|')): v for k, v in zip(z['keys'], z['B1a'])}}
    arms_dir = v5_root / 'arms'
    arms_dir.mkdir()
    seal_arms(arms_dir, comps, comps['B1a'], ['I1_nb_likelihood'], 0.95)
    run_no_pythonpath('v5_evaluate.py', '--extraction-root', v5_root / 'extraction',
                      '--prepared', v5_gated, '--sealed-root', arms_dir, v5_root / 'sealed',
                      '--output-root', v5_root / 'evaluation',
                      '--manifests', v5_root / 'manifests', '--protocol', v5_root / 'protocol.yaml')
    assert (v5_root / 'evaluation/summary.json').is_file()
    assert measured_test_deltas  # imported sanity check

    # 2. Multi-shard v6 evaluation + protocol alignment + negative tamper guards.
    v6_root = tmp_path_factory.mktemp('v6multi') / 'study'
    make_dataset(v6_root, cells=CELLS, protocol_path='configs/protocol_v6.yaml')
    common = ['--manifests', v6_root / 'manifests', '--protocol', v6_root / 'protocol.yaml']
    for start, stop in [(0, 2), (2, 3)]:
        run_no_pythonpath('v6_extract.py', '--obs', v6_root / 'obs_metadata.parquet',
                          '--gene-metadata', v6_root / 'gene_metadata.parquet',
                          '--shard-dir', v6_root / 'shards', '--output-root', v6_root / 'extraction',
                          '--shard-start', start, '--shard-stop', stop, *common)
    run_no_pythonpath('v6_prepare.py', '--extraction-root', v6_root / 'extraction',
                      '--output-root', v6_root / 'prepared', *common)
    # Multi-plate C01 & C03 at 5000nM (plate3 + thin plate4) must NOT be dropped from residual targets!
    with np.load(v6_root / 'prepared/train_residual_targets.npz') as z:
        assert len(z['fallback_keys']) == 0
        assert int(z['b1a_fallback_replicates']) > 0
    run_no_pythonpath('v6_baselines.py', '--prepared', v6_root / 'prepared',
                      '--output-root', v6_root / 'sealed', *common)
    run_no_pythonpath('v6_cheap_report.py', '--prepared', v6_root / 'prepared',
                      '--sealed', v6_root / 'sealed',
                      '--output', v6_root / 'reports/cheap_report.md', '--protocol', v6_root / 'protocol.yaml')
    cheap = json.loads((v6_root / 'reports/cheap_report.json').read_text(encoding='utf-8'))
    assert 'B2c' in cheap['d7_margins_over_chance']

    seal_synthetic_arms(v6_root, v6_root / 'prepared', v6_root / 'protocol.yaml')
    v6_gated = switch_gates_on(v6_root / 'prepared', v6_root / 'prepared_gated')
    run_no_pythonpath('v6_evaluate.py', '--extraction-root', v6_root / 'extraction',
                      '--prepared', v6_gated, '--sealed', v6_root / 'sealed',
                      '--output-root', v6_root / 'evaluation', *common)
    ev = json.loads((v6_root / 'evaluation/evaluation_v6.json').read_text(encoding='utf-8'))
    ep = ev['endpoints']
    assert ep['S1_above_chance']['mean_accuracy'] - 0.5 == pytest.approx(ep['S1_above_chance']['vs_B0']['point_estimate'])
    assert 'M2_pseudobulk_residual_scaled_minus_B1p' in ep['S5_rmse_on_de_genes']
    assert 0.0 <= ev['secondary']['m2_rmse_calibration']['scale_lambda'] <= 1.0
    assert ev['secondary']['cross_sample_replicates']['n_keys'] >= 1
    assert 'full_rmse' in pd.read_csv(v6_root / 'evaluation/per_compound.tsv', sep='\t').columns
    assert 'full_rmse' in pd.read_csv(v6_root / 'evaluation/summary.tsv', sep='\t').columns

    # Empty extraction directory must raise a clean error, not IndexError.
    empty_ext = v6_root / 'empty_extraction'
    empty_ext.mkdir()
    bad_empty = run_no_pythonpath('v6_evaluate.py', '--extraction-root', empty_ext,
                                  '--prepared', v6_gated, '--sealed', v6_root / 'sealed',
                                  '--output-root', v6_root / 'eval_empty', *common, check=False)
    assert bad_empty.returncode != 0 and 'no extraction part found' in bad_empty.stderr

    # Tampered protocol sha256 in baselines seal must be rejected.
    bad_sealed = v6_root / 'sealed_bad_proto'
    shutil.copytree(v6_root / 'sealed', bad_sealed)
    bseal = json.loads((bad_sealed / 'baselines_v6_seal.json').read_text(encoding='utf-8'))
    bseal['inputs']['protocol']['sha256'] = '0' * 64
    (bad_sealed / 'baselines_v6_seal.json').write_text(json.dumps(bseal), encoding='utf-8')
    bad_proto = run_no_pythonpath('v6_evaluate.py', '--extraction-root', v6_root / 'extraction',
                                  '--prepared', v6_gated, '--sealed', bad_sealed,
                                  '--output-root', v6_root / 'eval_bad_proto', *common, check=False)
    assert bad_proto.returncode != 0 and 'protocol sha256' in bad_proto.stderr

    # Tampered extraction part file must be rejected against prepare_receipt['inputs'].
    bad_ext = v6_root / 'ext_tampered'
    shutil.copytree(v6_root / 'extraction', bad_ext)
    shards_tsv = next(bad_ext.glob('part_*/shards.tsv'))
    shards_tsv.write_text(shards_tsv.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    bad_part = run_no_pythonpath('v6_evaluate.py', '--extraction-root', bad_ext,
                                 '--prepared', v6_gated, '--sealed', v6_root / 'sealed',
                                 '--output-root', v6_root / 'eval_bad_part', *common, check=False)
    assert bad_part.returncode != 0 and 'differ from those the preparation read' in bad_part.stderr


@pytest.mark.parametrize('script', SCRIPTS_WITH_ARGPARSE)
def test_scripts_execute_help_without_pythonpath(script):
    """Every v4-v6 CLI script must locate src/drugperturb on its own without PYTHONPATH=src."""
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    res = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--help'],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, f'{script} failed without PYTHONPATH:\n{res.stderr}'


def test_transfer_v2_empty_cohort_and_kaggle_and_nextflow_guards(tmp_path, monkeypatch):
    """Empty cohorts in transfer_v2, missing kernel name in push.py, kaggle templates, and main.nf guards."""
    from drugperturb import transfer_v2 as t
    spec = importlib.util.spec_from_file_location('transfer_fix', ROOT / 'tests/test_transfer_v2.py')
    fixtures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixtures)
    counts, wells, qualified, qc = fixtures.fixture()
    pairs = t.alternate_controls(wells, qualified, qc, [])
    strict, alternate = t.measured_responses(counts, qualified, pairs, [], ['g1', 'zero'])
    assert strict.shape == (0, 2) and alternate.shape == (0, 2)
    empty_cohort = {'ids': [], 'groups': [], 'gate_met': False}
    empty_preds = {m: np.empty((0, 2), dtype=float) for m in t.A_METHODS}
    evaluated = t.evaluate_context(counts, wells, qualified, qc, empty_cohort, empty_preds, ['g1', 'zero'])
    assert evaluated['per_compound'].empty and evaluated['sensitivity_compounds'] == 0

    # kaggle/push.py kernel without name must fail cleanly with argparse error (exit code 2), not KeyError.
    res = subprocess.run([sys.executable, str(ROOT / 'kaggle/push.py'), 'kernel'],
                         cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 2 and 'kernel name' in res.stderr

    # Every kaggle/*.py file must compile cleanly and carry valid Python defaults before push.py substitution.
    for kfile in sorted((ROOT / 'kaggle').glob('*.py')):
        py_compile.compile(str(kfile), doraise=True)
    for extract_name in ('v5_extract.py', 'v6_extract.py'):
        ns = {}
        line = next(l for l in (ROOT / 'kaggle' / extract_name).read_text().splitlines()
                    if l.startswith('SHARD_START'))
        exec(line, ns)
        assert ns['SHARD_START'] == 0 and ns['SHARD_STOP'] == 3388

    # Verify push.py template substitution writes valid Python with custom smoke and shard values.
    push_spec = importlib.util.spec_from_file_location('kaggle_push_mod', ROOT / 'kaggle/push.py')
    push_mod = importlib.util.module_from_spec(push_spec)
    push_spec.loader.exec_module(push_mod)
    monkeypatch.setattr(push_mod, 'BUILD', tmp_path / 'build')
    monkeypatch.setattr(push_mod, 'kaggle', lambda *a: 'pushed')
    push_mod.push_kernel('acct', 'k3-chemcpa', smoke=3)
    k3_rendered = (tmp_path / 'build/k3-chemcpa/k3_fit.py').read_text(encoding='utf-8')
    assert "METHOD = 'chemcpa'" in k3_rendered and 'SMOKE = 3' in k3_rendered
    push_mod.push_kernel('acct', 'v6-e1', smoke=None, shards='10:20')
    v6e_rendered = (tmp_path / 'build/v6-e1-10-20/v6_extract.py').read_text(encoding='utf-8')
    assert 'SHARD_START, SHARD_STOP = (10, 20)' in v6e_rendered

    # main.nf must guard active containerEngine without container_image and drain streams via consumeProcessOutput.
    nf = (ROOT / 'main.nf').read_text(encoding='utf-8')
    assert 'workflow.containerEngine && !params.container_image' in nf
    assert 'consumeProcessOutput' in nf


def test_v6_report_comparator_descriptions_and_same_split_headroom():
    """reports/v6/report.md and synthesis reports must state accurate comparator definitions and headroom."""
    v6_report = (ROOT / 'reports/v6/report.md').read_text(encoding='utf-8')
    assert 'B1r, context training mean of residuals' in v6_report
    assert 'B2r, Morgan2048 Tanimoto nearest neighbour on the residual' in v6_report
    assert 'B2c, Morgan2048 Tanimoto nearest neighbour on the contrast' in v6_report
    for false_label in ('B1r, Ridge', 'B2r, descriptor Ridge', 'B2c, descriptor Ridge', '0.0015 of room'):
        assert false_label not in v6_report
    assert '0.0042' in v6_report

    synthesis = (ROOT / 'reports/synthesis.md').read_text(encoding='utf-8')
    assert '0.0042 of room' in synthesis and '0.0015' not in synthesis
    synthesis_zh = (ROOT / 'reports/synthesis.zh-CN.md').read_text(encoding='utf-8')
    assert '0.0042' in synthesis_zh and '0.0015' not in synthesis_zh


def test_local_markdown_and_html_links_resolve():
    """Every relative markdown and HTML link in tracked files must resolve inside the repository."""
    md_rx = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')
    html_rx = re.compile(r'(?:href|src)="([^"]+)"')
    broken = []
    for rel in _tracked_files():
        path = ROOT / rel
        if path.suffix not in ('.md', '.html'):
            continue
        text = path.read_text(encoding='utf-8')
        if path.suffix == '.md':
            text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
        for raw_target in md_rx.findall(text) + html_rx.findall(text):
            target = raw_target.strip().split()[0]
            if target.startswith(('http://', 'https://', 'mailto:', '#', 'data:')):
                continue
            clean = target.split('#', 1)[0].split('?', 1)[0]
            if clean and not (path.parent / clean).resolve().exists():
                broken.append(f'{rel} -> {target}')
    assert not broken, 'Broken local links:\n' + '\n'.join(broken[:20])
