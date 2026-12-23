"""Recorded-reference baselines for NEW recordings, Z-normalized with the Kashiwabara pool.

Companion of znorm_new.py for the five recorded-reference configurations of
baselines_recorded.py (references = the author's four renditions tokyo/kansai/tarui/kagoshima.WAV):
  f0dtw_rec      F0 DTW against the recorded renditions (proposed measure, recorded-reference configuration)
  w2v_L9_dtw     wav2vec2 XLSR-53 layer 9, frame-level DTW
  w2v_L24_dtw    wav2vec2 XLSR-53 layer 24, frame-level DTW
  w2v_L9_mean    layer 9, time-averaged embedding, cosine distance
  w2v_L24_mean   layer 24, time-averaged embedding, cosine distance
  meanlevel_rec  |mean(speaker item contour) - mean(recorded rendition)| (added 2026-11-02, no paper run)
  emd_rec        1-D Wasserstein distance between the centered contours (added 2026-11-02, no paper run)
Definitions (distance tensors, mismatched-item pool mu/sd, score rows) are identical to
baselines_recorded.py / norm_scores.py; the pool tensors are cached in
<pool_dir>/tensor_pool.npz and the pool scores are checked against <pool_dir>/<method>.csv.

Usage
  ~/venvs/accent2026/bin/python baselines_recorded_new.py --audio_dir <16000convert> --align_dir <alignments> \
      [--out_dir results_endpoint] [--pool_dir results_recorded_refs]
Outputs (in --out_dir; same columns as znorm_new.py, read by endpoint_test.py when present)
  speaker_scores_rec.csv       new speakers, long format (file x method)
  kashiwabara_scores_rec.csv   the 68 Kashiwabara speakers, same methods
Needs `transformers` (pip) and the cached HF model facebook/wav2vec2-large-xlsr-53 for new recordings
(the Kashiwabara embeddings are cached in cache_w2v/).
"""
import os, sys, glob, argparse
import numpy as np, pandas as pd, torch, librosa
from scipy.stats import wasserstein_distance
from numba import njit

ap = argparse.ArgumentParser()
ap.add_argument("--audio_dir", required=True)
ap.add_argument("--align_dir", required=True)
ap.add_argument("--out_dir", default=None)
ap.add_argument("--pool_dir", default=None, help="results_recorded_refs (paper run)")
a = ap.parse_args()
sys.argv = [sys.argv[0]]
import place_items as P
P.args.center = "mean"; P.args.distinct_only = True
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; ids = [x["i"] for x in P.USED]; J = len(ids)
POOL = a.pool_dir or f"{P.HERE}/results_recorded_refs"
OUT = a.out_dir or f"{P.HERE}/results_endpoint"; os.makedirs(OUT, exist_ok=True)
METHODS = ["f0dtw_rec", "w2v_L9_dtw", "w2v_L24_dtw", "w2v_L24_mean", "w2v_L9_mean", "meanlevel_rec", "emd_rec"]
CHECKED = METHODS[:5]   # methods with paper-run csv in --pool_dir
LAYERS = (9, 24); FPS_W2V = 50.0

# ---------- distances (copied from baselines_recorded.py) ----------
@njit(cache=True)
def _dtw_md(X, Y, band):
    n, m = X.shape[0], Y.shape[0]
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - band); j1 = min(m, i + band)
        for j in range(j0, j1 + 1):
            c = 0.0
            for k in range(X.shape[1]):
                d = X[i - 1, k] - Y[j - 1, k]; c += d * d
            c = np.sqrt(c)
            v = D[i - 1, j] + 1.1
            t = D[i, j - 1] + 1.1
            if t < v: v = t
            t = D[i - 1, j - 1] + c
            if t < v: v = t
            D[i, j] = v
    return D[n, m] / (n + m)
def dtw_md(X, Y):
    if len(X) < 2 or len(Y) < 2: return np.nan
    band = max(int(0.15 * max(len(X), len(Y))), abs(len(X) - len(Y))) + 1
    return float(_dtw_md(X.astype(np.float64), Y.astype(np.float64), band))
def cos(a_, b_):
    a_, b_ = a_.mean(0), b_.mean(0); return float(1 - a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))

# ---------- wav2vec embeddings (cached per file stem) ----------
_model = {}
def w2v_items(path, spans, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    cf = f"{cache_dir}/{os.path.splitext(os.path.basename(path))[0]}.npz"
    if not os.path.exists(cf):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        if not _model:
            _model["fe"] = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
            _model["m"] = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53").eval()
        y, _ = librosa.load(path, sr=16000, mono=True)
        with torch.inference_mode():
            out = _model["m"](**_model["fe"](y, sampling_rate=16000, return_tensors="pt"), output_hidden_states=True)
        np.savez_compressed(cf, **{f"L{L}": out.hidden_states[L][0].numpy().astype(np.float16) for L in LAYERS})
    d = np.load(cf); H = {L: d[f"L{L}"].astype(np.float32) for L in LAYERS}
    items = {}
    for i in ids:
        s, e, _ = spans[i]; s0, s1 = int(s * FPS_W2V), int(np.ceil(e * FPS_W2V))
        items[i] = {L: H[L][s0:s1] for L in LAYERS}
    return items

def load_speaker(path, align_csv, cache_dir):
    spans = P.item_spans(align_csv)
    return dict(w2v=w2v_items(path, spans, cache_dir), f0=P.extract(path, spans))

def tensors(S, R):
    """[J track, J ref, 4] per method; S = speaker dict, R = {variety: informant dict}."""
    T = {m: np.full((J, J, 4), np.nan) for m in METHODS}
    for ai, i in enumerate(ids):
        for b, j in enumerate(ids):
            for k, v in enumerate(A):
                r = R[v]
                if S["f0"] is not None and S["f0"][i] is not None and r["f0"][j] is not None:
                    zs_, zr_ = S["f0"][i], r["f0"][j]
                    T["f0dtw_rec"][ai, b, k] = P.series_distance(P.center(zs_), P.center(zr_), P.args.alpha, P.args.band)
                    T["meanlevel_rec"][ai, b, k] = abs(np.nanmean(zs_) - np.nanmean(zr_))
                    cs, cr = P.center(zs_), P.center(zr_)
                    T["emd_rec"][ai, b, k] = wasserstein_distance(cs[np.isfinite(cs)], cr[np.isfinite(cr)])
                T["w2v_L9_dtw"][ai, b, k] = dtw_md(S["w2v"][i][9], r["w2v"][j][9])
                T["w2v_L24_dtw"][ai, b, k] = dtw_md(S["w2v"][i][24], r["w2v"][j][24])
                T["w2v_L24_mean"][ai, b, k] = cos(S["w2v"][i][24], r["w2v"][j][24])
                T["w2v_L9_mean"][ai, b, k] = cos(S["w2v"][i][9], r["w2v"][j][9])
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

# ---------- 1. informants + Kashiwabara pool ----------
CACHE_POOL = f"{P.HERE}/cache_w2v"
pool_files = sorted(os.path.basename(f) for f in glob.glob(f"{P.args.audio_dir}/*.WAV"))
kash = [f for f in pool_files if f not in P.INFORMANT]
def pool_speaker(f): return load_speaker(f"{P.args.audio_dir}/{f}", f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv", CACHE_POOL)
R = {v: pool_speaker(f"{v}.WAV") for v in A}
tp = f"{POOL}/tensor_pool.npz"
have = dict(np.load(tp)) if os.path.exists(tp) else {}
if all(f"{m}|{f}" in have for m in METHODS for f in kash):
    TK = {f: {m: have[f"{m}|{f}"] for m in METHODS} for f in kash}
else:
    print(f"computing pool tensors for {len(kash)} Kashiwabara speakers (cached embeddings) ...")
    TK = {}
    for n, f in enumerate(kash, 1):
        TK[f] = tensors(pool_speaker(f), R)
        if n % 10 == 0: print(f"  {n}/{len(kash)}")
    np.savez_compressed(tp, **{f"{m}|{f}": TK[f][m] for f in kash for m in METHODS})
MU = {m: pool_stats(np.stack([TK[f][m] for f in kash])) for m in METHODS}
kdf = pd.DataFrame([score_row(TK[f][m], *MU[m], f, "kashiwabara", m) for f in kash for m in METHODS])
kdf.to_csv(f"{OUT}/kashiwabara_scores_rec.csv", index=False)
for m in METHODS:
    K = kdf[kdf.method == m].set_index("file"); cols = ["z_tokyo", "z_kansai", "z_tarui", "z_kagoshima"]
    if m in CHECKED:
        ref = pd.read_csv(f"{POOL}/{m}.csv").set_index("file")
        diff = float(np.nanmax(np.abs(K.loc[ref.index, cols].values - ref[cols].values)))
        chk = f"max |z - paper z| = {diff:.2e} ({'OK' if diff < 1e-6 else 'MISMATCH'})"
    else:
        chk = "(no paper csv; new baseline)"
        if not os.path.exists(f"{POOL}/{m}.csv"): K.reset_index().drop(columns=["role"]).to_csv(f"{POOL}/{m}.csv", index=False)
    print(f"pool check {m:13s} {chk}  z_nearest {K.z_nearest.value_counts().to_dict()}  median z_dT-dK {K.z_dT_minus_dK.median():+.3f}")

# ---------- 2. new recordings ----------
CACHE_NEW = f"{P.HERE}/cache_w2v_new"
files = sorted(glob.glob(f"{a.audio_dir}/*.wav") + glob.glob(f"{a.audio_dir}/*.WAV"))
rows = []
for path in files:
    name = os.path.basename(path); base = os.path.splitext(name)[0]
    ac = f"{a.align_dir}/{base}.csv"
    if not os.path.exists(ac): print("no alignment:", name); continue
    S = load_speaker(path, ac, CACHE_NEW)
    if S["f0"] is None: print("F0 extraction failed:", name)
    T = tensors(S, R)
    for m in METHODS: rows.append(score_row(T[m], *MU[m], name, "new2026", m))
    r = rows[-len(METHODS)]
    print(f"{name}: items {r['n_items']}  f0dtw_rec z T/K/Ta/Kg = {r['z_tokyo']:+.3f}/{r['z_kansai']:+.3f}/{r['z_tarui']:+.3f}/{r['z_kagoshima']:+.3f}  nearest {r['z_nearest']}  "
          + "  ".join(f"{m}:{rows[-len(METHODS)+k]['z_nearest']}" for k, m in enumerate(METHODS) if m != "f0dtw_rec"))
pd.DataFrame(rows).to_csv(f"{OUT}/speaker_scores_rec.csv", index=False)
print(f"DONE {len(files)} files -> {OUT}/speaker_scores_rec.csv, {OUT}/kashiwabara_scores_rec.csv")
