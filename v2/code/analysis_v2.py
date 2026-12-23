"""Flat-reference bias checks, permutation null, bootstrap CIs, cohort breakdown
for results_v2 (center=mean, distinct_only)."""
import os, sys, json, numpy as np, pandas as pd
sys.argv = [sys.argv[0], "--center", "mean", "--distinct_only"]
import place_items as P
P.args.center = "mean"; P.args.distinct_only = True; P.args.ref_scale = os.environ.get("REF_SCALE", "none")
P.USED = [x for x in P.USED if len({x["patterns"]["tokyo"], x["patterns"]["kansai"], x["patterns"]["tarui"]}) > 1]
A = P.A; rng = np.random.default_rng(2025)
R = os.environ.get("RES", "results_v2")
spk = pd.read_csv(f"{R}/speaker_placements.csv"); it = pd.read_csv(f"{R}/item_distances.csv")
K = spk[spk.role == "kashiwabara"].reset_index(drop=True); Kit = it[~it.file.isin(P.INFORMANT)]
out = {}

# ---- 1. flatness of references and who wins
print("=== 1. reference flatness (std of centered ref) vs win share over Kashiwabara ===")
rows = []
for x in P.USED:
    sub = Kit[Kit.item == x["i"]]; vc = sub.nearest.value_counts(normalize=True)
    for v in A:
        ref = P.REFS[x["i"]][v]
        if ref is None: continue
        rows.append(dict(item=x["romaji"], variety=v, ref_std=float(np.std(ref - ref.mean())), win=float(vc.get(v, 0)),
                         pattern=x["patterns"][v]))
fl = pd.DataFrame(rows)
# within each item, is the flattest reference the winner more often than 1/n?
win_flat = 0; n_items = 0
for item, g in fl.groupby("item"):
    n_items += 1
    if g.sort_values("ref_std").iloc[0].win == g.win.max(): win_flat += 1
from scipy.stats import spearmanr
rho, p = spearmanr(fl.ref_std, fl.win)
print(f"flattest reference is the item winner in {win_flat}/{n_items} items; Spearman(ref_std, win share) rho={rho:.2f} p={p:.3f}")
out["flat_winner_items"] = f"{win_flat}/{n_items}"; out["spearman_refstd_win"] = (round(rho, 3), round(p, 3))

# speaker-level: does low item variance predict picking flat refs?
tr_std = []
for f in K.file:
    tr = P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
    for x in P.USED:
        z = tr[x["i"]]
        if z is None: continue
        near = Kit[(Kit.file == f) & (Kit.item == x["i"])].nearest.values
        if len(near) == 0: continue
        g = fl[fl.item == x["romaji"]].set_index("variety").ref_std
        tr_std.append(dict(file=f, item=x["romaji"], track_std=float(np.nanstd(z)), chose_flattest=int(near[0] == g.idxmin())))
ts = pd.DataFrame(tr_std)
q = pd.qcut(ts.track_std, 4, labels=["Q1 low var", "Q2", "Q3", "Q4 high var"])
print("P(chose flattest ref) by track-variance quartile:", ts.groupby(q, observed=True).chose_flattest.mean().round(3).to_dict())
out["p_flat_by_var_quartile"] = ts.groupby(q, observed=True).chose_flattest.mean().round(3).to_dict()

# ---- 2. permutation null: compare each track with the references of a *different* item (same length class)
print("\n=== 2. permutation null (track vs references of a mismatched item) ===")
def place_with_refs(refmap):
    rows = []
    for f in K.file:
        tr = P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
        D = {v: [] for v in A}
        for x in P.USED:
            z = tr[x["i"]]
            if z is None: continue
            zc, rcs = P.prep_refs(z, refmap[x["i"]])
            for v in A:
                if rcs[v] is None: continue
                d = P.series_distance(zc, rcs[v], P.args.alpha, P.args.band)
                if np.isfinite(d): D[v].append(d)
        D = {v: np.mean(D[v]) for v in A}
        rows.append(dict(file=f, **{f"d_{v}": D[v] for v in A}, nearest=min(D, key=D.get), dTK=D["tokyo"] - D["kansai"]))
    return pd.DataFrame(rows)
ids = [x["i"] for x in P.USED]
null_tarui, null_dTK = [], []
for rep in range(20):
    perm = rng.permutation(ids)
    refmap = {i: P.REFS[j] for i, j in zip(ids, perm)}
    dfp = place_with_refs(refmap)
    null_tarui.append((dfp.nearest == "tarui").mean()); null_dTK.append(dfp.dTK.median())
obs_tarui = (K.nearest == "tarui").mean()
print(f"observed Tarui share {obs_tarui:.3f}; mismatched-reference null: mean {np.mean(null_tarui):.3f} sd {np.std(null_tarui):.3f} range [{min(null_tarui):.3f},{max(null_tarui):.3f}]")
print(f"observed median dT-dK {K.dT_minus_dK.median():+.4f}; null mean {np.mean(null_dTK):+.4f} sd {np.std(null_dTK):.4f}")
out["null_tarui"] = (round(float(np.mean(null_tarui)), 3), round(float(np.std(null_tarui)), 3)); out["obs_tarui"] = round(float(obs_tarui), 3)

# ---- 3. bootstrap CIs (speaker level, 10000)
print("\n=== 3. speaker-level bootstrap 95% CI ===")
B = 10000; n = len(K)
stats = {"tarui_share": [], "tokyo_share": [], "kansai_share": [], "r": [], "s": [], "dTK_median": []}
for b in range(B):
    smp = K.iloc[rng.integers(0, n, n)]
    stats["tarui_share"].append((smp.nearest == "tarui").mean()); stats["tokyo_share"].append((smp.nearest == "tokyo").mean())
    stats["kansai_share"].append((smp.nearest == "kansai").mean())
    stats["r"].append(smp.r_TaK.mean()); stats["s"].append(smp.s_idx.mean()); stats["dTK_median"].append(smp.dT_minus_dK.median())
ci = {}
for k, v in stats.items():
    lo, hi = np.percentile(v, [2.5, 97.5]); ci[k] = (round(float(lo), 4), round(float(hi), 4)); print(f"{k}: [{lo:.3f}, {hi:.3f}]")
out["bootstrap_ci"] = ci
print("point: tarui %.3f tokyo %.3f kansai %.3f r %.3f s %.3f dTK %.4f" % ((K.nearest == "tarui").mean(), (K.nearest == "tokyo").mean(), (K.nearest == "kansai").mean(), K.r_TaK.mean(), K.s_idx.mean(), K.dT_minus_dK.median()))

# ---- 4. cohort breakdown
print("\n=== 4. cohort ===")
meta = pd.read_csv(f"{P.ROOT}/tacl2025/speaker_metadata_deid.csv")
meta["key"] = meta.subject_id.astype(str)
K["key"] = K.file.str.replace(".WAV", "", regex=False)
m = K.merge(meta[["key", "cohort", "sex", "dial_self_kansai", "dial_self_local", "dial_self_kanto"]], on="key", how="left")
print("matched metadata:", m.cohort.notna().sum(), "/", len(m))
for c, g in m.groupby("cohort"):
    print(f"cohort {c}: n={len(g)} tarui {(g.nearest=='tarui').mean():.2f} tokyo {(g.nearest=='tokyo').mean():.2f} dTK median {g.dT_minus_dK.median():+.4f} r {g.r_TaK.mean():.3f}")
from scipy.stats import kruskal
print("Kruskal dT-dK by cohort:", kruskal(*[g.dT_minus_dK.values for _, g in m.groupby("cohort")]))
for lab, col in [("self=kansai", "dial_self_kansai"), ("self=local", "dial_self_local")]:
    g = m[m[col] == 1]; print(f"{lab}: n={len(g)} tarui {(g.nearest=='tarui').mean():.2f} dTK median {g.dT_minus_dK.median():+.4f}")
m.to_csv(f"{R}/speaker_placements_with_meta.csv", index=False)
json.dump(out, open(f"{R}/analysis_summary.json", "w"), indent=1, default=str)
print("DONE")
