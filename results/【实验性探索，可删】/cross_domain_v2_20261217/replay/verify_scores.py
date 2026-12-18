"""Audit all published scores and fixed-threshold metrics using NumPy, without loading weights."""
import hashlib
import numpy as np
from replay import ROOT, DIRECTIONS, VIEWS, rows, check_files

HEADS = ('final_raw', 'layer19', 'fusion')
PARENT = ROOT.parent


def audit():
    check_files()
    splits = {}
    for split, n, views in [('train', 4500, VIEWS), ('val', 2000, VIEWS), ('test', 6500, ('O', 'U'))]:
        m = rows(ROOT / 'indices' / (split + '.csv'))
        assert len(m) == n and [int(r['bank_row']) for r in m] == list(range(n))
        ids = [r['image_id'] for r in m]
        assert len(set(ids)) == n
        splits[split] = {r['image_id']: r for r in m}
        for view in views:
            with np.load(ROOT / 'features' / f'{split}_{view}.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['image_id'].astype(str), ids)
                np.testing.assert_array_equal(z['label'], [int(r['label']) for r in m])
                for name, dim in [('final_raw', 768), ('layer19_raw', 1024)]:
                    x = z[name]
                    assert x.dtype == np.float16 and x.shape == (n, dim) and np.isfinite(x).all()
                for d in DIRECTIONS:
                    order = sorted((int(r[d+'_row']), int(r['bank_row'])) for r in m if r[d+'_row'])
                    assert [i for i, _ in order] == list(range(len(order)))
                    np.testing.assert_array_equal(z[d], [i for _, i in order])
    assert len(set.union(*(set(r['sha256'] for r in m.values()) for m in splits.values()))) == 13000
    extra = rows(ROOT / 'indices' / 'ffhq_celeba.csv')
    assert len({(r['source'], r['shard'], r['shard_row']) for r in extra}) == len(extra) == 2250
    for r in extra:
        ref = splits[r['split']][r['image_id']]
        assert ref['sha256'] == r['sha256'] and ref['source'] == r['source']
    for r in rows(PARENT / 'training_heads.csv'):
        if r['experiment'] == 'E3':
            f = ROOT / 'weights' / f"{r['direction']}_E3_{r['head']}_seed{r['seed']}_epoch100.pt"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == r['file_sha256']
    cals = {(r['direction'], int(r['experiment'][1:]), int(r['seed']), r['head']): r
            for r in rows(PARENT / 'calibration.csv')}
    metrics = rows(PARENT / 'metrics.csv') + rows(PARENT / 'optional_palette_metrics.csv')
    count = 0
    for d in DIRECTIONS:
        for split, size, conditions in [('val', 1500, VIEWS), ('test', 5500, ('O', 'U'))]:
            with np.load(ROOT / 'scores' / f'{d}_{split}.npz', allow_pickle=False) as z:
                data = z['logits']
                assert data.shape == (4, 3, len(conditions), size, 3) and np.isfinite(data).all()
                np.testing.assert_array_equal(z['views'], conditions)
                m = sorted((r for r in splits[split].values() if r[d + '_row']),
                           key=lambda r: int(r[d + '_row']))
                np.testing.assert_array_equal(z['image_id'].astype(str), [r['image_id'] for r in m])
                np.testing.assert_array_equal(z['label'], [int(r['label']) for r in m])
                source = z['source']
                np.testing.assert_array_equal(source, [r['source'] for r in m])
            for a, s in np.ndindex(4, 3):
                x = data[a, s]
                c = cals[d, a, s, 'fusion']
                fusion = .5 * sum((x[:, :, i] - float(c['median_' + h])) / float(c['iqr_' + h])
                                  for i, h in enumerate(('final', 'layer19')))
                np.testing.assert_allclose(fusion, x[:, :, 2], atol=1e-12, rtol=0)
                if split == 'val':
                    assert (source == 'imdb').sum() == 1000
                    real = x[:, source == 'imdb', :]
                    q1, med, q3 = np.percentile(real, [25, 50, 75], axis=(0, 1))
                    for i, h in enumerate(('final', 'layer19')):
                        np.testing.assert_allclose([med[i], q3[i]-q1[i]],
                                                   [float(c['median_'+h]), float(c['iqr_'+h])], atol=1e-12, rtol=0)
                    cuts = np.nextafter(np.sort(real, axis=1)[:, -11, :].max(axis=0), np.inf)
                    np.testing.assert_array_equal(cuts, [float(cals[d, a, s, h]['threshold']) for h in HEADS])
            if split == 'test':
                for r in metrics:
                    if r['direction'] != d:
                        continue
                    a, s, h = int(r['experiment'][1:]), int(r['seed']), r['head']
                    cut = float(cals[d, a, s, h]['threshold'])
                    assert cut == float(r['threshold'])
                    z = data[a, s, conditions.index(r['view']), :, HEADS.index(h)]
                    real = np.sort(z[source == r['real_source']])
                    fake = z[source == r['fake_source']]
                    assert (len(real), len(fake)) == (int(r['n_real']), int(r['n_fake']))
                    assert (real >= cut).sum() == int(r['FP']) and (fake >= cut).sum() == int(r['TP'])
                    auc = (np.searchsorted(real, fake, 'left') + np.searchsorted(real, fake, 'right')).mean() / (2 * len(real))
                    assert abs(auc-float(r['AUC'])) < 1e-12
                    count += 1
    assert count == 1296 and len(cals) == 72
    print('Verified 8 feature banks, 12 E3 checkpoints, 72 thresholds and 1,296 metric rows.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python without -O.')
    audit()
