"""Item-level (bunsetsu) speaker placement, v2.

Pipeline per recording
  pYIN F0 (16 kHz, hop 10 ms) -> speaker-level semitone + MAD-z over voiced frames
  of the used items -> per-item track (aligned span, end padded) -> per-item DTW
  against per-item symbolic references of 4 varieties -> speaker pole distance =
  mean over items.  DTW band always admits a path (no length-mismatch 'unknown').
Baselines per item: |mean z| difference, 1-D Wasserstein (EMD).
Also: speaker x speaker item-averaged DTW -> MDS.
"""
import os, sys, json, glob, argparse
import numpy as np, pandas as pd, librosa
from scipy.signal import savgol_filter
from scipy.stats import wasserstein_distance
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "."
ap = argparse.ArgumentParser()
ap.add_argument("--audio_dir", default=f"{ROOT}/音声praat/16000convert")
ap.add_argument("--align_dir", default=f"{HERE}/alignments")
ap.add_argument("--out_dir", default=f"{HERE}/results")
ap.add_argument("--r_level", type=float, default=0.0, help="level for R symbol (paper text: 0.5; original code: 0.0)")
ap.add_argument("--alpha", type=float, default=0.7)
ap.add_argument("--band", type=float, default=0.15)
ap.add_argument("--end_pad", type=float, default=0.12)
ap.add_argument("--frames_per_mora", type=int, default=12)
ap.add_argument("--min_voiced", type=int, default=5)
ap.add_argument("--no_pairwise", action="store_true")
ap.add_argument("--distinct_only", action="store_true", help="drop items whose Tokyo/Kansai/Tarui patterns are identical")
ap.add_argument("--ref_scale", default="none", choices=["none","track"], help="track: scale all references of an item by a common factor so their mean std equals the track std")
ap.add_argument("--center", default="mean", choices=["none","mean","zscore"], help="per-item centering of track and reference before DTW/EMD")
args = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
os.makedirs(args.out_dir, exist_ok=True)
SR, HOP, FPS = 16000, 160, 100
A = ["tokyo", "kansai", "tarui", "kagoshima"]
INFORMANT = {f"{a}.WAV": a for a in A}
items = [it for it in json.load(open(f"{HERE}/items.json"))["items"]]
USED = [it for it in items if it["use"] and not (args.distinct_only and len({it["patterns"]["tokyo"], it["patterns"]["kansai"], it["patterns"]["tarui"]}) == 1)]
TILT = dict(tokyo=-0.05, kansai=-0.10, tarui=-0.08, kagoshima=0.0)
if os.environ.get("TILT_COMMON") is not None:  # sensitivity run (2026-12-10): one common declination for all varieties
    TILT = {v: float(os.environ["TILT_COMMON"]) for v in A}

# ---------------- DTW ----------------
@njit(cache=True)
def _dtw(a, b, band, ins_c, del_c, sub_c):
    n, m = a.shape[0], b.shape[0]
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0 = max(1, i - band); j1 = min(m, i + band)
        for j in range(j0, j1 + 1):
            cost = abs(a[i - 1] - b[j - 1]) * sub_c
            v = D[i - 1, j] + del_c
            t = D[i, j - 1] + ins_c
            if t < v: v = t
            t = D[i - 1, j - 1] + cost
            if t < v: v = t
            D[i, j] = v
    return D[n, m] / (n + m)

def dtw_cost(a, b, band_ratio):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2: return np.nan
    band = max(int(band_ratio * max(len(a), len(b))), abs(len(a) - len(b))) + 1
    return _dtw(a.astype(np.float64), b.astype(np.float64), band, 1.1, 1.1, 1.0)

def series_distance(z1, z2, alpha, band_ratio):
    v1, v2 = z1[np.isfinite(z1)], z2[np.isfinite(z2)]
    if len(v1) < 3 or len(v2) < 3: return np.nan
    ds = dtw_cost(v1, v2, band_ratio)
    dd = dtw_cost(np.gradient(v1), np.gradient(v2), band_ratio)
    return alpha * ds + (1 - alpha) * dd

def center(z):
    if args.center == "none": return z
    v = np.isfinite(z); out = z.copy()
    out[v] = z[v] - z[v].mean()
    if args.center == "zscore" and z[v].std() > 1e-6: out[v] = out[v] / z[v].std()
    return out

def prep_refs(z, refs_item):
    """centered track + centered (optionally amplitude-matched) references of one item"""
    zc = center(z)
    rcs = {v: (center(r) if r is not None else None) for v, r in refs_item.items()}
    if args.ref_scale == "track":
        stds = [np.std(r) for r in rcs.values() if r is not None]
        k = np.nanstd(zc) / max(np.mean(stds), 1e-6)
        rcs = {v: (r * k if r is not None else None) for v, r in rcs.items()}
    return zc, rcs

# ---------------- references ----------------
def synth_ref(pattern, variety):
    lv = {"L": -1.0, "H": 1.0, "R": args.r_level}
    levels = [lv[c] for c in pattern]
    M = len(levels); T = args.frames_per_mora * M
    z = np.repeat(levels, args.frames_per_mora).astype(float)
    z += TILT[variety] * np.linspace(0, 1, T)
    return savgol_filter(z, 7, 3)

REFS = {it["i"]: {v: (synth_ref(it["patterns"][v], v) if it["patterns"][v] else None) for v in A} for it in USED}

# ---------------- extraction ----------------
def item_spans(align_csv):
    al = pd.read_csv(align_csv).sort_values("i")
    spans = {}
    starts = list(al.start) + [np.inf]
    for k, r in enumerate(al.itertuples()):
        end = min(r.end + args.end_pad, starts[k + 1] - 0.01, r.start + 1.5)
        spans[r.i] = (r.start, end, r.score)
    return spans

def extract(path, spans):
    cache = f"{HERE}/cache_f0"; os.makedirs(cache, exist_ok=True)
    cf = f"{cache}/{os.path.splitext(os.path.basename(path))[0]}.npy"
    if os.path.exists(cf):
        f0 = np.load(cf)
    else:
        y, _ = librosa.load(path, sr=SR, mono=True)
        f0, vflag, vprob = librosa.pyin(y, fmin=50, fmax=700, sr=SR, frame_length=1024, hop_length=HOP)
        f0 = np.where(vflag & np.isfinite(f0), f0, np.nan)
        np.save(cf, f0)
    # speaker-level normalization over voiced frames inside used items
    idx = np.zeros(len(f0), bool)
    for it in USED:
        s, e, _ = spans[it["i"]]; idx[int(s * FPS):int(np.ceil(e * FPS))] = True
    voiced = f0[idx & np.isfinite(f0)]
    if len(voiced) < 20: return None
    st = 12 * np.log2(f0 / np.median(voiced))
    st_v = st[idx & np.isfinite(st)]
    mad = np.median(np.abs(st_v - np.median(st_v)))
    if mad <= 0: return None
    z = (st - np.median(st_v)) / mad
    tracks = {}
    for it in USED:
        s, e, sc = spans[it["i"]]
        seg = z[int(s * FPS):int(np.ceil(e * FPS))].copy()
        v = np.isfinite(seg)
        if v.sum() < args.min_voiced: tracks[it["i"]] = None; continue
        # interpolate internal gaps < 250 ms, then smooth
        ii = np.arange(len(seg)); segi = seg.copy()
        segi[~v] = np.interp(ii[~v], ii[v], seg[v])
        first, last = np.where(v)[0][[0, -1]]
        segi = segi[first:last + 1]; vv = v[first:last + 1]
        # long gaps stay NaN
        gap = ~vv; run = 0
        for k in range(len(vv)):
            run = run + 1 if gap[k] else 0
            if run > 25: segi[k - run + 1:k + 1] = np.nan
        if np.isfinite(segi).sum() >= 7:
            fin = np.isfinite(segi); tmp = segi.copy(); tmp[~fin] = np.interp(ii[:len(segi)][~fin], ii[:len(segi)][fin], segi[fin])
            tmp = savgol_filter(tmp, 7, 3); tmp[~fin] = np.nan; segi = tmp
        tracks[it["i"]] = segi
    return tracks

# ---------------- main ----------------
if __name__ == "__main__":
    files = sorted(glob.glob(f"{args.audio_dir}/*.WAV") + glob.glob(f"{args.audio_dir}/*.wav"))
    speakers, item_rows, spk_rows = {}, [], []
    for f in files:
        name = os.path.basename(f); base = os.path.splitext(name)[0]
        ac = f"{args.align_dir}/{base}.csv"
        if not os.path.exists(ac): print("no alignment:", name); continue
        tr = extract(f, item_spans(ac))
        if tr is None: print("extraction failed:", name); continue
        speakers[name] = tr
        d_by_v = {v: [] for v in A}; base_mean = {v: [] for v in A}; base_emd = {v: [] for v in A}; votes = {v: 0 for v in A}; n_items = 0
        for it in USED:
            z = tr[it["i"]]
            if z is None: continue
            n_items += 1
            row = dict(file=name, item=it["i"], romaji=it["romaji"], n_voiced=int(np.isfinite(z).sum()))
            dd = {}
            zc, rcs = prep_refs(z, REFS[it["i"]])
            for v in A:
                ref = REFS[it["i"]][v]
                if ref is None: row[f"d_{v}"] = np.nan; continue
                rc = rcs[v]
                d = series_distance(zc, rc, args.alpha, args.band); dd[v] = d; row[f"d_{v}"] = d
                zv = z[np.isfinite(z)]
                row[f"mean_{v}"] = abs(zv.mean() - ref.mean()); row[f"emd_{v}"] = wasserstein_distance(zc[np.isfinite(zc)], rc)
                if np.isfinite(d): d_by_v[v].append(d); base_mean[v].append(row[f"mean_{v}"]); base_emd[v].append(row[f"emd_{v}"])
            fin = {k: x for k, x in dd.items() if np.isfinite(x)}
            if fin: near = min(fin, key=fin.get); votes[near] += 1; row["nearest"] = near
            item_rows.append(row)
        D = {v: (np.mean(d_by_v[v]) if d_by_v[v] else np.nan) for v in A}
        Bm = {v: (np.mean(base_mean[v]) if base_mean[v] else np.nan) for v in A}
        Be = {v: (np.mean(base_emd[v]) if base_emd[v] else np.nan) for v in A}
        def near_of(dct):
            fin = {k: x for k, x in dct.items() if np.isfinite(x)}; return min(fin, key=fin.get) if fin else "unknown"
        spk_rows.append(dict(file=name, role=("informant" if name in INFORMANT else "kashiwabara"), intended=INFORMANT.get(name, "tarui-zone"),
            n_items=n_items, **{f"d_{v}": D[v] for v in A}, nearest=near_of(D),
            dT_minus_dK=D["tokyo"] - D["kansai"], r_TaK=D["tarui"] / D["kansai"], s_idx=(D["kansai"] - D["tarui"]) / (D["kansai"] + D["tarui"]),
            **{f"vote_{v}": votes[v] / max(n_items, 1) for v in A},
            meanF0_nearest=near_of(Bm), meanF0_dT_minus_dK=Bm["tokyo"] - Bm["kansai"],
            emd_nearest=near_of(Be), emd_dT_minus_dK=Be["tokyo"] - Be["kansai"]))
    spk = pd.DataFrame(spk_rows); spk.to_csv(f"{args.out_dir}/speaker_placements.csv", index=False)
    pd.DataFrame(item_rows).to_csv(f"{args.out_dir}/item_distances.csv", index=False)

    print("\n=== informant recordings (positive control) ===")
    print(spk[spk.role == "informant"][["file", "n_items", "d_tokyo", "d_kansai", "d_tarui", "d_kagoshima", "nearest", "dT_minus_dK", "vote_tokyo", "vote_kansai", "vote_tarui", "vote_kagoshima", "meanF0_nearest", "emd_nearest"]].round(3).to_string(index=False))
    K = spk[spk.role == "kashiwabara"]
    print(f"\n=== Kashiwabara n={len(K)} ===")
    print("nearest (DTW):", K.nearest.value_counts().to_dict())
    print("nearest (meanF0):", K.meanF0_nearest.value_counts().to_dict(), "| nearest (EMD):", K.emd_nearest.value_counts().to_dict())
    print("dT-dK: median %.4f  IQR [%.4f, %.4f]" % (K.dT_minus_dK.median(), K.dT_minus_dK.quantile(.25), K.dT_minus_dK.quantile(.75)))
    print("r=dTa/dK: mean %.3f ; s: mean %.3f" % (K.r_TaK.mean(), K.s_idx.mean()))
    print("mean vote share:", {v: round(K[f"vote_{v}"].mean(), 3) for v in A})
    print("mean pole distances:", {v: round(K[f"d_{v}"].mean(), 4) for v in A})
    print("items per speaker: min %d median %d" % (K.n_items.min(), K.n_items.median()))

    if not args.no_pairwise:
        names = list(speakers); n = len(names); M = np.full((n, n), np.nan)
        for i in range(n):
            M[i, i] = 0
            for j in range(i + 1, n):
                ds = []
                for it in USED:
                    a, b = speakers[names[i]][it["i"]], speakers[names[j]][it["i"]]
                    if a is None or b is None: continue
                    d = series_distance(center(a), center(b), args.alpha, args.band)
                    if np.isfinite(d): ds.append(d)
                M[i, j] = M[j, i] = np.mean(ds) if ds else np.nan
        pd.DataFrame(M, index=names, columns=names).to_csv(f"{args.out_dir}/pairwise_item_dtw.csv")
        from sklearn.manifold import MDS
        Mm = np.nan_to_num(M, nan=np.nanmax(M))
        xy = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress="auto").fit_transform(Mm)
        pd.DataFrame(dict(file=names, x=xy[:, 0], y=xy[:, 1])).to_csv(f"{args.out_dir}/mds.csv", index=False)
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        col = dict(tokyo="tab:blue", kansai="tab:red", tarui="tab:green", kagoshima="tab:purple")
        kk = [k for k, nm in enumerate(names) if nm not in INFORMANT]
        ax.scatter(xy[kk, 0], xy[kk, 1], s=24, c="0.6", label="Kashiwabara (n=%d)" % len(kk))
        for k, nm in enumerate(names):
            if nm in INFORMANT:
                ax.scatter(xy[k, 0], xy[k, 1], s=180, marker="*", c=col[INFORMANT[nm]], edgecolor="k", label=f"informant: {INFORMANT[nm]}")
        ax.set_xlabel("MDS 1"); ax.set_ylabel("MDS 2"); ax.legend(fontsize=8); ax.set_title("Item-averaged DTW distance between recordings")
        fig.tight_layout(); fig.savefig(f"{args.out_dir}/mds.png", dpi=150)
        print("pairwise + MDS saved")
    print("DONE")
