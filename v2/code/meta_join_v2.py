"""Re-join Z-norm speaker scores with de-identified metadata using the numeric prefix of the
file name as key (7 files carry a different naming scheme), and recompute the age analysis."""
import numpy as np, pandas as pd, sys
from scipy.stats import kruskal, spearmanr, mannwhitneyu
R = sys.argv[1] if len(sys.argv) > 1 else "results_znorm_track"
s = pd.read_csv(f"{R}/speaker_scores.csv")
m = pd.read_csv("../../../speaker_metadata_deid.csv")
m["num"] = m.subject_id.astype(str).str.split("_").str[0].astype(int)
K = s[s.role == "kashiwabara"].copy(); K["num"] = K.file.str.split("_").str[0].astype(int)
cols = ["num","age","cohort","sex","dial_self_kansai","dial_self_local","dial_self_kanto","dial_self_dk",
        "audio_aff_kansai","audio_aff_tokyo","audio_aff_tarui","audio_aff_kagoshima","out_residency_1_years"]
j = K.merge(m[cols], on="num", how="left")
assert j.num.is_unique and m.num.is_unique
print("matched:", j.cohort.notna().sum(), "/", len(j))
j.to_csv(f"{R}/speaker_scores_with_meta68.csv", index=False)
ax = "z_dT_minus_dK"
bands = [(13,19),(20,34),(35,49),(50,64),(65,120)]
print("\nAge band | n | median axis | Tarui% | Tokyo% | Kansai%")
for lo,hi in bands:
    g = j[(j.age>=lo)&(j.age<=hi)]
    print(f"{lo}-{hi} | {len(g)} | {g[ax].median():+.3f} | {100*(g.z_nearest=='tarui').mean():.0f} | {100*(g.z_nearest=='tokyo').mean():.0f} | {100*(g.z_nearest=='kansai').mean():.0f}")
print("\ncohorts:")
for c,g in j.groupby("cohort"):
    print(f"cohort {c:.0f} n={len(g)} median {g[ax].median():+.3f} tarui {100*(g.z_nearest=='tarui').mean():.0f}% tokyo {100*(g.z_nearest=='tokyo').mean():.0f}%")
kw = kruskal(*[g[ax].values for _,g in j.groupby("cohort")]); print("Kruskal cohort:", kw)
rho = spearmanr(j.age, j[ax]); print("Spearman age:", rho)
mw = mannwhitneyu(j[j.sex=="F"][ax], j[j.sex=="M"][ax]); print("Sex MW:", mw, "medians F %+.3f M %+.3f" % (j[j.sex=="F"][ax].median(), j[j.sex=="M"][ax].median()))
for lab in ["dial_self_kansai","dial_self_local","dial_self_kanto"]:
    g = j[j[lab]==1]; print(f"{lab}: n={len(g)} median {g[ax].median():+.3f} tarui {100*(g.z_nearest=='tarui').mean():.0f}%")
g1, g2 = j[j.dial_self_kansai==1][ax], j[j.dial_self_local==1][ax]
print("MW kansai-self vs local-self:", mannwhitneyu(g1, g2))
# 65+ vs 20-64
a, b = j[j.age>=65][ax], j[(j.age>=20)&(j.age<=64)][ax]; print("MW 65+ vs 20-64:", mannwhitneyu(a,b))
a, b = j[j.age<20][ax], j[(j.age>=20)&(j.age<=64)][ax]; print("MW <20 vs 20-64:", mannwhitneyu(a,b))
