"""Read cached features, check the archived E3 heads, or refit them using the original training loop."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DIRECTIONS = ('stargan', 'vqgan')
BRANCHES = ('final_raw', 'layer19')
VIEWS = ('original', 'jpeg80', 'resize50')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_features(split, view, direction):
    """Return raw Final, raw Layer19, binary labels and IDs in this direction's exact order."""
    with np.load(ROOT / 'features' / f'{split}_{view}.npz', allow_pickle=False) as z:
        i = z[direction]
        return (z['final_raw'][i], z['layer19_raw'][i], z['label'][i],
                z['image_id'][i].astype(str))


def scores_to_csv(direction, split, dest):
    """Wide format. One row per (arm, seed, view, image), all three scores side by side."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f'{direction}_{split}.csv.gz'
    with np.load(ROOT / 'scores' / f'{direction}_{split}.npz', allow_pickle=False) as z:
        out = z['logits']
        ids, labels = z['image_id'].astype(str), z['label']
        views, origins = z['views'].astype(str), z['origin'].astype(str)
        source = z['source'].astype(str)
    with gzip.open(path, 'wt', encoding='utf-8', newline='') as f:
        wr = csv.writer(f, lineterminator='\n')
        wr.writerow(['direction', 'experiment', 'seed', 'split', 'view', 'image_id', 'source',
                     'label', 'final_logit', 'layer19_logit', 'fusion_score', 'origin'])
        for arm, seed, v in np.ndindex(out.shape[:3]):
            prefix = (direction, f'E{arm}', seed, split, views[v])
            wr.writerows((*prefix, k, src, int(y), *scores.tolist(), flag)
                         for k, src, y, scores, flag in zip(ids, source, labels, out[arm, seed, v], origins))
    print(path, int(np.prod(out.shape[:-1])), 'rows')


def check_files():
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Checksum mismatch: ' + name)
    print('Checksums OK')


def check_e3(direction, seeds, refit):
    import torch
    sys.path.insert(0, str(ROOT / 'source' / 'tmp' / 'ablation_rerun'))
    from run_controls import build_head, fit_head, normalize, scores_for
    from face_detection import common
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf8'))
    if common.HP != cfg['training_parameters'] or tuple(common.TRAIN_CONDITIONS) != VIEWS:
        raise ValueError('Mismatched training parameters')
    bank = {}
    for v in VIEWS:
        final, layer, y, ids = load_features('train', v, direction)
        if bank:
            np.testing.assert_array_equal(ids, train_ids)
            np.testing.assert_array_equal(y, train_y)
        train_ids, train_y = ids, y
        bank[v] = (final.astype(np.float32), normalize(layer))
    labels = torch.from_numpy(train_y.astype(np.float32))
    heads = {}
    for seed in seeds:
        heads[seed] = []
        for branch, name in enumerate(BRANCHES):
            file = ROOT / 'weights' / f'{direction}_E3_{name}_seed{seed}_epoch100.pt'
            ck = torch.load(file, weights_only=True, map_location='cpu')
            views = {v: torch.from_numpy(bank[v][branch]) for v in VIEWS}
            digest = hashlib.sha256(''.join(hashlib.sha256(bank[v][branch].tobytes()).hexdigest()
                                            for v in VIEWS).encode()).hexdigest()
            if digest != ck['meta']['bank_sha256']:
                raise ValueError('Training feature hash mismatch: ' + str(file))
            model = build_head('mlp', views['original'].shape[1])
            model.load_state_dict(ck['state'], strict=True)
            heads[seed].append(model.eval())
            if refit:
                new = fit_head(views, labels, seed, 'mixed3')
                diff = max((p - q).abs().max().item()
                           for p, q in zip(new.parameters(), model.parameters()))
                print(direction, name, seed, 'refit max abs parameter difference', diff, flush=True)
    print(direction, 'E3 training features verified', flush=True)
    for split in ('val', 'test'):
        with np.load(ROOT / 'scores' / f'{direction}_{split}.npz', allow_pickle=False) as z:
            saved, order, classes = z['logits'], z['image_id'].astype(str), z['label']
            conditions = z['views'].astype(str)
        cuts = (0, 1000, 1500) if split == 'val' else (0, 4000, 5000, 5500)
        worst = 0
        for v, condition in enumerate(conditions):
            final, layer, y, ids = load_features(split, condition, direction)
            np.testing.assert_array_equal(order, ids)
            np.testing.assert_array_equal(classes, y)
            for seed in seeds:
                for branch, x in enumerate((final.astype(np.float32), normalize(layer))):
                    values = np.concatenate([scores_for(heads[seed][branch], x[i:j])
                                             for i, j in zip(cuts, cuts[1:])])
                    expected = saved[3, seed, v, :, branch]
                    worst = max(worst, float(np.max(np.abs(expected - values))))
                    np.testing.assert_allclose(values, expected, atol=1e-4, rtol=1e-5)
        print(direction, split, 'E3 logits max abs difference', worst, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direction', choices=DIRECTIONS + ('both',), default='both')
    parser.add_argument('--seed', type=int, choices=range(3), help='Default: all three seeds')
    parser.add_argument('--refit', action='store_true', help='Retrain E3 in memory and compare weights')
    parser.add_argument('--csv', type=Path, help='Export every arm and seed as .csv.gz using only NumPy')
    parser.add_argument('--hash-only', action='store_true', help='Check SHA-256 then exit')
    args = parser.parse_args()
    check_files()
    if args.hash_only:
        return
    for d in DIRECTIONS if args.direction == 'both' else (args.direction,):
        if args.csv:
            for split in ('val', 'test'):
                scores_to_csv(d, split, args.csv)
        else:
            check_e3(d, range(3) if args.seed is None else [args.seed], args.refit)


if __name__ == '__main__':
    main()
