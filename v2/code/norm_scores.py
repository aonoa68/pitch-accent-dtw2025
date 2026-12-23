"""Reference-wise score normalization (Z-norm).
For every recording, every track item i, every reference item j and variety v, compute
d[i,j,v].  Matched: i==j.  For each (j,v) the mismatched pool (i!=j, all Kashiwabara
speakers) gives mu_jv, sd_jv.  Normalized score d' = (d[j,j,v]-mu_jv)/sd_jv.
Speaker pole score = mean_j d'_jv.  This removes the generic-shape advantage of any
reference family (e.g. plateau patterns).  Usage: REF_SCALE=none|track python norm_scores.py
"""
import os, sys, json, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
import place_items as P
P.args.center = "mean"; P.args.distinct_only = True; P.args.ref_scale = os.environ.get("REF_SCALE", "none")
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; ids = [x["i"] for x in P.USED]; J = len(ids)
OUT = f"results_znorm_{P.args.ref_scale}"; os.makedirs(OUT, exist_ok=True)
files = sorted(os.path.basename(f) for f in __import__("glob").glob(f"{P.args.audio_dir}/*.WAV"))
T = {}  # file -> array [J tracks, J refs, 4] of distances
for f in files:
    tr = P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
    D = np.full((J, J, 4), np.nan)
    for a, i in enumerate(ids):
        z = tr[i]
        if z is None: continue
        for b, j in enumerate(ids):
            zc, rcs = P.prep_refs(z, P.REFS[j])
            for k, v in enumerate(A):
                if rcs[v] is None: continue
                D[a, b, k] = P.series_distance(zc, rcs[v], P.args.alpha, P.args.band)
    T[f] = D
np.savez_compressed(f"{OUT}/tensor.npz", files=files, ids=ids, **{f: T[f] for f in files})
kash = [f for f in files if f not in P.INFORMANT]
# pooled mismatched statistics per (ref item b, variety k), Kashiwabara only, i != j
stack = np.stack([T[f] for f in kash])  # [N, J, J, 4]
mask = ~np.eye(J, dtype=bool)
mu = np.full((J, 4), np.nan); sd = np.full((J, 4), np.nan)
for b in range(J):
    for k in range(4):
        pool = stack[:, mask[:, b], b, k].ravel(); pool = pool[np.isfinite(pool)]
        if len(pool) > 10: mu[b, k], sd[b, k] = pool.mean(), pool.std()
rows = []
for f in files:
    D = T[f]; matched = np.array([D[b, b, :] for b in range(J)])  # [J,4]
    zs = (matched - mu) / sd
    raw = np.nanmean(matched, 0); nrm = np.nanmean(zs, 0)
    votes = pd.Series([A[int(np.nanargmin(zs[b]))] for b in range(J) if np.isfinite(zs[b]).sum() >= 3]).value_counts(normalize=True)
    rows.append(dict(file=f, role="informant" if f in P.INFORMANT else "kashiwabara", intended=P.INFORMANT.get(f, "tarui-zone"),
        **{f"raw_{v}": raw[k] for k, v in enumerate(A)}, raw_nearest=A[int(np.nanargmin(raw))],
        **{f"z_{v}": nrm[k] for k, v in enumerate(A)}, z_nearest=A[int(np.nanargmin(nrm))],
        z_dT_minus_dK=nrm[0] - nrm[1], z_dTa_minus_dK=nrm[2] - nrm[1], z_dTa_minus_dT=nrm[2] - nrm[0],
        **{f"zvote_{v}": votes.get(v, 0.0) for v in A}))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/speaker_scores.csv", index=False)
print(f"=== ref_scale={P.args.ref_scale}: informants (score-normalized) ===")
print(df[df.role == "informant"][["file", "z_tokyo", "z_kansai", "z_tarui", "z_kagoshima", "z_nearest", "raw_nearest", "zvote_tokyo", "zvote_kansai", "zvote_tarui", "zvote_kagoshima"]].round(3).to_string(index=False))
K = df[df.role == "kashiwabara"]
print("Kashiwabara z_nearest:", K.z_nearest.value_counts().to_dict(), "| raw_nearest:", K.raw_nearest.value_counts().to_dict())
print("z scores mean:", {v: round(K[f"z_{v}"].mean(), 3) for v in A})
print("z_dT-dK median %+.3f IQR [%+.3f,%+.3f]; z_dTa-dK median %+.3f; z_dTa-dT median %+.3f" % (K.z_dT_minus_dK.median(), K.z_dT_minus_dK.quantile(.25), K.z_dT_minus_dK.quantile(.75), K.z_dTa_minus_dK.median(), K.z_dTa_minus_dT.median()))
print("mean zvote:", {v: round(K[f"zvote_{v}"].mean(), 3) for v in A})
# per-item: which variety wins after normalization
print("per-item z-winner share (Kashiwabara):")
per = []
for b, j in enumerate(ids):
    x = [u for u in P.USED if u["i"] == j][0]
    zs = np.stack([(T[f][b, b, :] - mu[b]) / sd[b] for f in kash]); ok = np.isfinite(zs).sum(1) >= 3
    w = pd.Series([A[int(np.nanargmin(r))] for r in zs[ok]]).value_counts(normalize=True)
    per.append(dict(item=x["romaji"], **{v: round(w.get(v, 0), 2) for v in A}, pT=x["patterns"]["tokyo"], pK=x["patterns"]["kansai"], pTa=x["patterns"]["tarui"]))
print(pd.DataFrame(per).to_string(index=False))
# bootstrap
rng = np.random.default_rng(2025); n = len(K); bs = {"tarui": [], "tokyo": [], "kansai": [], "dTK": []}
for _ in range(10000):
    s = K.iloc[rng.integers(0, n, n)]
    for v in ["tarui", "tokyo", "kansai"]: bs[v].append((s.z_nearest == v).mean())
    bs["dTK"].append(s.z_dT_minus_dK.median())
print("bootstrap 95% CI:", {k: tuple(np.round(np.percentile(v, [2.5, 97.5]), 3)) for k, v in bs.items()})
print("DONE")
