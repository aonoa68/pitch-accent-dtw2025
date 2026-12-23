"""Reference-wise (Z-norm) scores for NEW recordings, normalized with the Kashiwabara pool.

The paper reports the scores of norm_scores.py (REF_SCALE=track): for every reference item j
and variety v, the matched distance d[j,j,v] is standardized by the mean/sd of the mismatched
pool (track item i != j) over the 68 Kashiwabara speakers.  New speakers must be scored with
the SAME mu/sd, so this script
  1. reloads the Kashiwabara DTW tensor from results_znorm_track/tensor.npz,
  2. computes (and caches) the same tensors for two symbolic-reference baselines
     (mean level, EMD) for the Kashiwabara speakers,
  3. computes the three tensors for every new recording in --audio_dir, and
  4. writes Z-norm scores with exactly the same definitions as norm_scores.py.

Usage
  ~/venvs/accent2026/bin/python znorm_new.py --audio_dir <16000convert> --align_dir <alignments> \
      [--out_dir results_endpoint] [--pool_dir results_znorm_track]

Outputs (in --out_dir)
  speaker_scores.csv       new speakers, long format: one row per (file, method)
  kashiwabara_scores.csv   Kashiwabara + informant rows recomputed for the same three methods
                           (method f0dtw_sym must reproduce <pool_dir>/speaker_scores.csv; checked)
Methods: f0dtw_sym (proposed), meanlevel_sym, emd_sym.
"""
import os, sys, glob, argparse
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance

ap = argparse.ArgumentParser()
ap.add_argument("--audio_dir", required=True)
ap.add_argument("--align_dir", required=True)
ap.add_argument("--out_dir", default=None)
ap.add_argument("--pool_dir", default=None, help="results_znorm_track (paper run)")
ap.add_argument("--ref_scale", default="track")
a = ap.parse_args()
sys.argv = [sys.argv[0]]
import place_items as P
P.args.center = "mean"; P.args.distinct_only = True; P.args.ref_scale = a.ref_scale
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; ids = [x["i"] for x in P.USED]; J = len(ids)
POOL = a.pool_dir or f"{P.HERE}/results_znorm_{a.ref_scale}"
OUT = a.out_dir or f"{P.HERE}/results_endpoint"; os.makedirs(OUT, exist_ok=True)
METHODS = ["f0dtw_sym", "meanlevel_sym", "emd_sym"]

def tensors(tr):
    """[J track, J ref, 4] distance tensors for one speaker's item tracks, per method."""
    T = {m: np.full((J, J, 4), np.nan) for m in METHODS}
    for ai, i in enumerate(ids):
        z = tr[i]
        if z is None: continue
        zv = z[np.isfinite(z)]
        for b, j in enumerate(ids):
            zc, rcs = P.prep_refs(z, P.REFS[j])
            zcf = zc[np.isfinite(zc)]
            for k, v in enumerate(A):
                ref = P.REFS[j][v]
                if ref is None: continue
                T["f0dtw_sym"][ai, b, k] = P.series_distance(zc, rcs[v], P.args.alpha, P.args.band)
                T["meanlevel_sym"][ai, b, k] = abs(zv.mean() - ref.mean())
                T["emd_sym"][ai, b, k] = wasserstein_distance(zcf, rcs[v])
    return T

def pool_stats(stack):
    mask = ~np.eye(J, dtype=bool)
    mu = np.full((J, 4), np.nan); sd = np.full((J, 4), np.nan)
    for b in range(J):
        for k in range(4):
            pool = stack[:, mask[:, b], b, k].ravel(); pool = pool[np.isfinite(pool)]
            if len(pool) > 10: mu[b, k], sd[b, k] = pool.mean(), pool.std()
    return mu, sd

def score_row(D, mu, sd, name, role, method):
    matched = np.array([D[b, b, :] for b in range(J)]); zs = (matched - mu) / sd
    raw = np.nanmean(matched, 0); nrm = np.nanmean(zs, 0)
    votes = pd.Series([A[int(np.nanargmin(zs[b]))] for b in range(J) if np.isfinite(zs[b]).sum() >= 3]).value_counts(normalize=True)
    return dict(file=name, role=role, method=method, n_items=int(np.isfinite(matched).any(1).sum()),
                **{f"raw_{v}": raw[k] for k, v in enumerate(A)}, raw_nearest=A[int(np.nanargmin(raw))],
                **{f"z_{v}": nrm[k] for k, v in enumerate(A)}, z_nearest=A[int(np.nanargmin(nrm))],
                z_dT_minus_dK=nrm[0] - nrm[1], z_dTa_minus_dK=nrm[2] - nrm[1], z_dTa_minus_dT=nrm[2] - nrm[0],
                raw_dT_minus_dK=raw[0] - raw[1], **{f"zvote_{v}": votes.get(v, 0.0) for v in A})

# ---- 1-2. Kashiwabara pool ----
npz = np.load(f"{POOL}/tensor.npz")
pool_files = list(npz["files"]); assert list(npz["ids"]) == ids, "item set differs from the pool run"
kash = [f for f in pool_files if f not in P.INFORMANT]
TK = {f: {"f0dtw_sym": npz[f]} for f in pool_files}
bl = f"{POOL}/tensor_baselines.npz"
if os.path.exists(bl):
    z = np.load(bl)
    for f in pool_files:
        for m in METHODS[1:]: TK[f][m] = z[f"{m}|{f}"]
else:
    print("computing baseline tensors for the pool (cached F0) ...")
    for f in pool_files:
        tr = P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
        T = tensors(tr)
        for m in METHODS[1:]: TK[f][m] = T[m]
    np.savez_compressed(bl, **{f"{m}|{f}": TK[f][m] for f in pool_files for m in METHODS[1:]})
MU = {m: pool_stats(np.stack([TK[f][m] for f in kash])) for m in METHODS}
rows = [score_row(TK[f][m], *MU[m], f, ("informant" if f in P.INFORMANT else "kashiwabara"), m) for f in pool_files for m in METHODS]
kdf = pd.DataFrame(rows); kdf.to_csv(f"{OUT}/kashiwabara_scores.csv", index=False)
ref = pd.read_csv(f"{POOL}/speaker_scores.csv").set_index("file")
chk = kdf[kdf.method == "f0dtw_sym"].set_index("file")
diff = float(np.nanmax(np.abs(chk.loc[ref.index, ["z_tokyo", "z_kansai", "z_tarui", "z_kagoshima"]].values - ref[["z_tokyo", "z_kansai", "z_tarui", "z_kagoshima"]].values)))
print(f"pool check: max |z - paper z| = {diff:.2e}  ({'OK' if diff < 1e-9 else 'MISMATCH'})")
for m in METHODS:
    K = kdf[(kdf.method == m) & (kdf.role == "kashiwabara")]
    print(f"  {m:14s} Kashiwabara z_nearest {K.z_nearest.value_counts().to_dict()}  median z_dT-dK {K.z_dT_minus_dK.median():+.3f}")

# ---- 3-4. new recordings ----
files = sorted(glob.glob(f"{a.audio_dir}/*.wav") + glob.glob(f"{a.audio_dir}/*.WAV"))
new_rows = []
for path in files:
    name = os.path.basename(path); base = os.path.splitext(name)[0]
    ac = f"{a.align_dir}/{base}.csv"
    if not os.path.exists(ac): print("no alignment:", name); continue
    tr = P.extract(path, P.item_spans(ac))
    if tr is None: print("extraction failed:", name); continue
    T = tensors(tr)
    for m in METHODS: new_rows.append(score_row(T[m], *MU[m], name, "new2026", m))
    r = new_rows[-3]
    print(f"{name}: items {r['n_items']}  z T/K/Ta/Kg = {r['z_tokyo']:+.3f}/{r['z_kansai']:+.3f}/{r['z_tarui']:+.3f}/{r['z_kagoshima']:+.3f}  nearest {r['z_nearest']}  z_dT-dK {r['z_dT_minus_dK']:+.3f}")
ndf = pd.DataFrame(new_rows); ndf.to_csv(f"{OUT}/speaker_scores.csv", index=False)
print(f"DONE {len(files)} files -> {OUT}/speaker_scores.csv, {OUT}/kashiwabara_scores.csv")
