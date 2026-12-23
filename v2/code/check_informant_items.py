"""Per-item fidelity of the author's renditions to the symbolic references.
Reads results_znorm_track/tensor.npz (from norm_scores.py, REF_SCALE=track), applies the
same Kashiwabara-pool Z-norm, and reports for each informant recording which variety is
nearest item by item.  Written 2026-12-01 to answer: does kagoshima.WAV realize the
A/B-derived Kagoshima patterns?  Output: results_znorm_track/informant_items.csv
"""
import sys, json, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
import place_items as P
A = P.A
t = np.load('results_znorm_track/tensor.npz', allow_pickle=True)
files = list(t['files']); ids = list(t['ids']); J = len(ids)
items = {x['i']: x for x in json.load(open('items.json'))['items']}
kash = [f for f in files if f not in P.INFORMANT]
stack = np.stack([t[f] for f in kash]); mask = ~np.eye(J, dtype=bool)
mu = np.full((J, 4), np.nan); sd = np.full((J, 4), np.nan)
for b in range(J):
    for k in range(4):
        pool = stack[:, mask[:, b], b, k].ravel(); pool = pool[np.isfinite(pool)]
        if len(pool) > 10: mu[b, k], sd[b, k] = pool.mean(), pool.std()
rows = []
for f, own in P.INFORMANT.items():
    D = t[f]
    for b, j in enumerate(ids):
        z = (D[b, b, :] - mu[b]) / sd[b]; it = items[j]
        if np.isfinite(z).sum() < 3: continue
        pats = it['patterns']; pown = pats[own]
        distinct = pown is not None and all(pats[v] != pown for v in A if v != own)
        zo = z[A.index(own)]
        rows.append(dict(file=f, own=own, item=it['romaji'], pattern_own=pown, distinct_pattern=distinct,
            **{f'z_{v}': round(z[k], 3) for k, v in enumerate(A)},
            nearest=A[int(np.nanargmin(z))], own_is_nearest=(A[int(np.nanargmin(z))] == own),
            margin=(round(np.nanmin([z[k] for k, v in enumerate(A) if v != own]) - zo, 3) if np.isfinite(zo) else np.nan)))
df = pd.DataFrame(rows); df.to_csv('results_znorm_track/informant_items.csv', index=False)
for f, g in df.groupby('file', sort=False):
    h = g[g.z_kagoshima.notna() | (g.own != 'kagoshima')]
    scored = g[g[f'z_{g.own.iloc[0]}'].notna()]; d = scored[scored.distinct_pattern]
    print(f"{f}: own nearest {scored.own_is_nearest.sum()}/{len(scored)} items; on items whose own pattern is distinct from all others {d.own_is_nearest.sum()}/{len(d)}; "
          f"misses: {list(scored[~scored.own_is_nearest].item)}")
