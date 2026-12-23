"""Item-level baselines anchored on the 4 informant recordings (recorded references):
  F0-DTW (ours, recorded refs), wav2vec2 XLSR-53 layer 9 / 24 frame-DTW and mean-pool cosine.
All scored raw and with reference-wise Z-norm (mismatched-item pool), like norm_scores.py.
"""
import os, sys, glob, json, numpy as np, pandas as pd, torch, librosa
from numba import njit
sys.argv = [sys.argv[0]]
import place_items as P
P.args.center = "mean"; P.args.distinct_only = True
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; ids = [x["i"] for x in P.USED]; J = len(ids)
OUT = "results_recorded_refs"; os.makedirs(OUT, exist_ok=True)
files = sorted(os.path.basename(f) for f in glob.glob(f"{P.args.audio_dir}/*.WAV"))
inf = {v: f"{v}.WAV" for v in A}
spans = {f: P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv") for f in files}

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

# ---------- wav2vec embeddings (cached) ----------
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
cache = f"{P.HERE}/cache_w2v"; os.makedirs(cache, exist_ok=True)
def w2v_items(f):
    cf = f"{cache}/{os.path.splitext(f)[0]}.npz"
    if not os.path.exists(cf):
        global model, fe
        if "model" not in globals():
            fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
            model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53").eval()
        y, _ = librosa.load(f"{P.args.audio_dir}/{f}", sr=16000, mono=True)
        with torch.inference_mode():
            out = model(**fe(y, sampling_rate=16000, return_tensors="pt"), output_hidden_states=True)
        hs = {L: out.hidden_states[L][0].numpy().astype(np.float16) for L in (9, 24)}
        np.savez_compressed(cf, L9=hs[9], L24=hs[24])
    d = np.load(cf); H = {9: d["L9"].astype(np.float32), 24: d["L24"].astype(np.float32)}
    fps = 50.0
    items = {}
    for i in ids:
        s, e, _ = spans[f][i]; a, b = int(s * fps), int(np.ceil(e * fps))
        items[i] = {L: H[L][a:b] for L in (9, 24)}
    return items
W = {f: w2v_items(f) for f in files}
F0 = {f: P.extract(f"{P.args.audio_dir}/{f}", spans[f]) for f in files}
print("embeddings ready")

# ---------- distance tensors: [J track, J ref, 4 poles] per method ----------
def cos(a, b):
    a, b = a.mean(0), b.mean(0); return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
methods = {
    "f0dtw_rec": lambda f, i, v, j: (P.series_distance(P.center(F0[f][i]), P.center(F0[inf[v]][j]), P.args.alpha, P.args.band) if F0[f][i] is not None and F0[inf[v]][j] is not None else np.nan),
    "w2v_L9_dtw": lambda f, i, v, j: dtw_md(W[f][i][9], W[inf[v]][j][9]),
    "w2v_L24_dtw": lambda f, i, v, j: dtw_md(W[f][i][24], W[inf[v]][j][24]),
    "w2v_L24_mean": lambda f, i, v, j: cos(W[f][i][24], W[inf[v]][j][24]),
    "w2v_L9_mean": lambda f, i, v, j: cos(W[f][i][9], W[inf[v]][j][9]),
}
kash = [f for f in files if f not in P.INFORMANT]
summary = []
for name, fn in methods.items():
    T = {}
    for f in kash:
        D = np.full((J, J, 4), np.nan)
        for a, i in enumerate(ids):
            for b, j in enumerate(ids):
                for k, v in enumerate(A):
                    D[a, b, k] = fn(f, i, v, j)
        T[f] = D
    stack = np.stack([T[f] for f in kash]); mask = ~np.eye(J, dtype=bool)
    mu = np.full((J, 4), np.nan); sd = np.full((J, 4), np.nan)
    for b in range(J):
        for k in range(4):
            pool = stack[:, mask[:, b], b, k].ravel(); pool = pool[np.isfinite(pool)]
            if len(pool) > 10: mu[b, k], sd[b, k] = pool.mean(), pool.std()
    rows = []
    for f in kash:
        matched = np.array([T[f][b, b, :] for b in range(J)]); zs = (matched - mu) / sd
        raw = np.nanmean(matched, 0); nrm = np.nanmean(zs, 0)
        rows.append(dict(file=f, method=name, **{f"raw_{v}": raw[k] for k, v in enumerate(A)}, raw_nearest=A[int(np.nanargmin(raw))],
                         **{f"z_{v}": nrm[k] for k, v in enumerate(A)}, z_nearest=A[int(np.nanargmin(nrm))], z_dT_minus_dK=nrm[0] - nrm[1], raw_dT_minus_dK=raw[0] - raw[1]))
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/{name}.csv", index=False)
    s = dict(method=name, raw_nearest=df.raw_nearest.value_counts().to_dict(), z_nearest=df.z_nearest.value_counts().to_dict(),
             z_dTK_median=round(df.z_dT_minus_dK.median(), 3), z_dTK_IQR=(round(df.z_dT_minus_dK.quantile(.25), 3), round(df.z_dT_minus_dK.quantile(.75), 3)),
             raw_dTK_median=round(df.raw_dT_minus_dK.median(), 4))
    summary.append(s); print(s)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
print("DONE")
