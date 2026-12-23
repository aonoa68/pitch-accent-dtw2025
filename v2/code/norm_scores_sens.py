"""Sensitivity variant of norm_scores.py: env ALPHA (default 0.7), CENTER (mean|zscore), REF_SCALE (track).
Writes results_znorm_sens_<tag>/speaker_scores.csv and prints informant + Kashiwabara z_nearest."""
import os, sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0]]
import place_items as P
P.args.center = os.environ.get("CENTER", "mean"); P.args.distinct_only = True
P.args.ref_scale = os.environ.get("REF_SCALE", "track"); P.args.alpha = float(os.environ.get("ALPHA", "0.7")); P.args.r_level = float(os.environ.get("R_LEVEL", "0.0")); P.args.band = float(os.environ.get("BAND", "0.15"))
P.REFS = {it["i"]: {v: (P.synth_ref(it["patterns"][v], v) if it["patterns"][v] else None) for v in P.A} for it in P.USED}  # regenerate with r_level
TAG = os.environ.get("TAG", f"a{P.args.alpha}_{P.args.center}_R{P.args.r_level}_b{P.args.band}")
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; ids = [x["i"] for x in P.USED]; J = len(ids)
OUT = f"results_znorm_sens_{TAG}"; os.makedirs(OUT, exist_ok=True)
files = sorted(os.path.basename(f) for f in __import__("glob").glob(f"{P.args.audio_dir}/*.WAV"))
T = {}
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
kash = [f for f in files if f not in P.INFORMANT]
stack = np.stack([T[f] for f in kash]); mask = ~np.eye(J, dtype=bool)
mu = np.full((J, 4), np.nan); sd = np.full((J, 4), np.nan)
for b in range(J):
    for k in range(4):
        pool = stack[:, mask[:, b], b, k].ravel(); pool = pool[np.isfinite(pool)]
        if len(pool) > 10: mu[b, k], sd[b, k] = pool.mean(), pool.std()
rows = []
for f in files:
    D = T[f]; matched = np.array([D[b, b, :] for b in range(J)]); zs = (matched - mu) / sd
    nrm = np.nanmean(zs, 0)
    rows.append(dict(file=f, role="informant" if f in P.INFORMANT else "kashiwabara", intended=P.INFORMANT.get(f, "tarui-zone"),
        **{f"z_{v}": nrm[k] for k, v in enumerate(A)}, z_nearest=A[int(np.nanargmin(nrm))], z_dT_minus_dK=nrm[0] - nrm[1]))
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/speaker_scores.csv", index=False)
np.savez_compressed(f"{OUT}/tensor.npz", files=np.array(files), ids=np.array(ids), **{f: T[f] for f in files})  # pool tensor for znorm_new.py (added 2026-12-10)
print(f"=== TAG={TAG} alpha={P.args.alpha} center={P.args.center} ref_scale={P.args.ref_scale} ===")
print(df[df.role == "informant"][["file", "z_tokyo", "z_kansai", "z_tarui", "z_kagoshima", "z_nearest"]].round(3).to_string(index=False))
K = df[df.role == "kashiwabara"]
print("Kashiwabara z_nearest:", K.z_nearest.value_counts().to_dict())
print("z_dT-dK median %+.3f" % K.z_dT_minus_dK.median())
base = pd.read_csv("results_znorm_track/speaker_scores.csv").set_index("file")
m = df.set_index("file").join(base[["z_nearest", "z_dT_minus_dK"]], rsuffix="_base")
Km = m[m.role == "kashiwabara"]
print("agreement with primary (Kashiwabara): %d/%d = %.1f%%" % ((Km.z_nearest == Km.z_nearest_base).sum(), len(Km), 100 * (Km.z_nearest == Km.z_nearest_base).mean()))
print("changed speakers:", int((Km.z_nearest != Km.z_nearest_base).sum()))
print("spearman axis vs primary: %.3f" % Km[["z_dT_minus_dK", "z_dT_minus_dK_base"]].corr(method="spearman").iloc[0, 1])
print("DONE")
