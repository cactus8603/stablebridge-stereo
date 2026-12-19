"""Offline paired held-out analysis of frozen stereo policies (no refitting)."""
import argparse
import json
from pathlib import Path
import numpy as np

METRICS = ('abs_px', 'over_1px_percent', 'd1_percent')


def bootstrap(data, rows, action, metric, repetitions=20000):
    """Paired cluster bootstrap, signed selected-minus-raw pixel-weighted change."""
    groups = np.unique(data['scene'][rows])
    weights = data['valid_pixels'][rows].astype(float)
    values = data['action_' + metric][rows]
    delta = values[np.arange(len(rows)), action] - values[:, 0]
    numerator = np.array([np.sum(weights[data['scene'][rows] == g] * delta[data['scene'][rows] == g]) for g in groups])
    denominator = np.array([np.sum(weights[data['scene'][rows] == g]) for g in groups])
    sample = np.random.default_rng(17).integers(len(groups), size=(repetitions, len(groups)))
    distribution = numerator[sample].sum(1) / denominator[sample].sum(1)
    return {'metric': metric, 'sign': 'selected minus raw; negative improves', 'estimate': float(numerator.sum()/denominator.sum()),
            'percentile_95_ci': np.quantile(distribution, [.025, .975]).tolist(), 'groups': groups.tolist(),
            'repetitions': repetitions, 'seed': 17, 'unit': 'percentage points' if metric.endswith('percent') else 'pixels',
            'scope': 'fixed fitted models and thresholds; group sampling uncertainty only'}


def summarize(data, rows, actions):
    weights = data['valid_pixels'][rows]
    result = {'rows': len(rows), 'valid_pixels': int(weights.sum()), 'groups': len(np.unique(data['scene'][rows])), 'policies': {}}
    for name, action in actions.items():
        abs_values = data['action_abs_px'][rows]
        delta = abs_values[np.arange(len(rows)), action] - abs_values[:, 0]
        policy = {'action_counts': np.bincount(action, minlength=3).tolist(),
                  'helped_abs_gt_0.001px': int(np.sum(delta < -.001)), 'harmed_abs_gt_0.001px': int(np.sum(delta > .001)),
                  'changed': int(np.sum(action != 0)), 'metrics': {}}
        for metric in METRICS:
            values = data['action_' + metric][rows]
            selected = values[np.arange(len(rows)), action]
            before = float(np.average(values[:, 0], weights=weights))
            after = float(np.average(selected, weights=weights))
            policy['metrics'][metric] = {'raw': before, 'selected': after, 'delta': after-before}
        result['policies'][name] = policy
    return result


def analyze(run):
    data = dict(np.load(run/'features.npz', allow_pickle=False))
    held = dict(np.load(run/'model/heldout_predictions.npz', allow_pickle=False))
    evaluation = json.loads((run/'model/evaluation.json').read_text())
    mask = held['split'] == 'test'
    rows = held['row_indices'][mask]
    for key in ('sample_id','scene','condition'):
        np.testing.assert_array_equal(held[key][mask], data[key][rows])
    np.testing.assert_array_equal(np.unique(data['scene'][rows]), sorted(evaluation['groups']['test']))
    assert np.all(data['severity'][rows][data['condition'][rows] != 'clean'] == 2)
    actions = {'trained_target': held['action'][mask], 'raw': np.zeros(len(rows),dtype=int),
               'fixed_denoise': np.ones(len(rows),dtype=int), 'fixed_sharpen': np.full(len(rows),2,dtype=int),
               'gt_best_of_three_abs': np.argmin(data['action_abs_px'][rows],axis=1)}
    if 'spring_test_action' in held:
        np.testing.assert_array_equal(rows, held['spring_test_row_indices'])
        actions['original_spring'] = held['spring_test_action']
    transfer_path = run/'transfer/heldout_predictions.npz'
    if transfer_path.exists():
        transfer = dict(np.load(transfer_path, allow_pickle=False))
        transfer_test = transfer['split'] == 'test'
        np.testing.assert_array_equal(rows, transfer['row_indices'][transfer_test])
        for key in ('sample_id', 'scene', 'condition'):
            np.testing.assert_array_equal(data[key][rows], transfer[key][transfer_test])
        actions['transfer_heldout'] = transfer['action'][transfer_test]
    conditions = data['condition'][rows]
    subsets = {'overall_native': conditions == 'clean', 'overall_corrupted': conditions != 'clean'}
    subsets.update({c: conditions == c for c in np.unique(conditions)})
    if evaluation['dataset'] == 'sintel':
        passes = np.array([s.split('/')[0] for s in data['sample_id'][rows]])
        for render in np.unique(passes):
            for c, m in list(subsets.items()):
                if '/' not in c:
                    subsets[render+'/'+c] = m & (passes == render)
    result = {'dataset': evaluation['dataset'], 'method': 'same TEST rows, valid-pixel weighted means; native plus severity-2 corruption only',
              'actions': ['raw', 'denoise', 'sharpen'], 'oracle': 'GT crop-wise best of three by Abs; diagnostic only',
              'id_checks': 'heldout row sample_id/scene/condition and test-group membership exact; Spring row indices exact',
              'subsets': {name: summarize(data, rows[m], {k:v[m] for k,v in actions.items()}) for name,m in subsets.items() if m.any()}}
    for label, release in [('overall_native','clean'),('overall_corrupted','corrupted')]:
        got = result['subsets'][label]['policies']['trained_target']['metrics']
        for metric in METRICS:
            np.testing.assert_allclose(got[metric]['selected'], evaluation['test'][release]['metrics'][metric]['routed']['valid_pixel_mean'], atol=1e-10)
    corrupt = subsets['overall_corrupted']
    primary = 'd1_percent' if evaluation['dataset']=='kitti2015' else 'abs_px'
    result['paired_cluster_bootstrap'] = {k: bootstrap(data, rows[corrupt],v[corrupt],primary) for k,v in actions.items() if k in ('trained_target','original_spring','transfer_heldout')}
    output = run/'breakdown.json'
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(output)
    for c in ('overall_native','overall_corrupted','gaussian_noise','impulse_noise','gaussian_blur','jpeg_compression'):
        s=result['subsets'][c]
        print(c, s['rows'], {k:{'abs':v['metrics']['abs_px']['selected'],'d1':v['metrics']['d1_percent']['selected'],'actions':v['action_counts'],'helped':v['helped_abs_gt_0.001px'],'harmed':v['harmed_abs_gt_0.001px']} for k,v in s['policies'].items()})
    print(result['paired_cluster_bootstrap'])

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    for run in parser.parse_args().runs: analyze(run)
