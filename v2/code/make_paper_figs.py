import os, sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.argv=[sys.argv[0]]
import place_items as P
P.args.center="mean"; P.args.distinct_only=True; P.args.ref_scale="track"
A=P.A; OUT=os.environ.get("OUT_DIR","../manuscript/figures"); col=dict(tokyo="tab:blue",kansai="tab:red",tarui="tab:green",kagoshima="tab:purple")
FIGS=os.environ.get("FIGS","2,3,4").split(",")
# end-point groups (new 2026 recordings): written by endpoint_test.py / znorm_new.py; optional until the data exist
EP=os.environ.get("ENDPOINT_DIR","results_endpoint")
GROUPS=[("tokyo","Tokyo-type\n(new)",col["tokyo"]),("kashiwabara","Kashiwabara\n(2018)","0.45"),("kansai","Kansai-type\n(new)",col["kansai"]),("kagoshima","Kagoshima\n(new)",col["kagoshima"])]
def endpoint_scores():
    """long table: participant_id, group_en, method, z_dT_minus_dK, z_nearest ... (new groups + Kashiwabara); None if absent"""
    if not (os.path.exists(f"{EP}/endpoint_speakers.csv") and os.path.exists(f"{EP}/speaker_scores.csv")): return None
    sp=pd.read_csv(f"{EP}/endpoint_speakers.csv")[["participant_id","group_en"]]
    sc=pd.read_csv(f"{EP}/speaker_scores.csv"); sc["participant_id"]=sc.file.str.replace(r"\.[^.]+$","",regex=True).str.upper()
    new=sc.merge(sp,on="participant_id")
    ka=pd.read_csv(f"{EP}/kashiwabara_scores.csv"); ka=ka[ka.role=="kashiwabara"].assign(group_en="kashiwabara")
    return pd.concat([new,ka],ignore_index=True)
def group_strip(ax, d, ax_col="z_dT_minus_dK", seed=7):
    """horizontal box + jittered points per group, groups top-to-bottom in GROUPS order"""
    rng=np.random.default_rng(seed); ys=[]; labels=[]
    present=[(g,l,c) for g,l,c in GROUPS if (d.group_en==g).any()]
    for k,(g,l,c) in enumerate(present):
        x=d[d.group_en==g][ax_col].dropna().values; y=len(present)-1-k; ys.append(y); labels.append(f"{l}  n={len(x)}")
        ax.boxplot(x,positions=[y],vert=False,widths=0.5,showfliers=False,whis=(5,95),
                   boxprops=dict(color=c,lw=1),whiskerprops=dict(color=c,lw=1),capprops=dict(color=c,lw=1),medianprops=dict(color=c,lw=2))
        ax.scatter(x,y+rng.uniform(-0.16,0.16,len(x)),s=14,color=c,alpha=0.55,edgecolor="none",zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels(labels,fontsize=8); ax.axvline(0,color="k",lw=0.6,ls="--"); ax.set_ylim(-0.6,len(present)-0.4)
    for sp_ in ("top","right"): ax.spines[sp_].set_visible(False)
files=sorted(f for f in os.listdir(P.args.audio_dir) if f.endswith(".WAV") and f not in P.INFORMANT)
def tracks(f): return P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
# ---- fig02 contours (centered), 4 items
if "2" in FIGS:
    pick=[(0,"konnichiwa"),(21,"nakigoega"),(25,"itsuka")]  # 3 phrases (2026-10-11: fig height + legibility)
    fig,axes=plt.subplots(len(pick),2,figsize=(8.4,2.45*len(pick)), gridspec_kw=dict(width_ratios=[1.15,1]))
    K8=[tracks(f) for f in files[:8]]; INF={v:tracks(f"{v}.WAV") for v in A}
    for r,(i,name) in enumerate(pick):
        x=[u for u in P.USED if u["i"]==i][0]; ax=axes[r,0]
        for tr in K8:
            z=tr[i]
            if z is not None: zc=P.center(z); ax.plot(np.linspace(0,1,len(zc)),zc,color="0.6",lw=0.8)
        for v in A:
            z=INF[v][i]
            if z is not None: zc=P.center(z); ax.plot(np.linspace(0,1,len(zc)),zc,color=col[v],lw=2,label=f"author: {v.capitalize()}")
        ax.set_title(f"{name}", fontsize=11, loc="left"); ax.set_ylabel("centered MAD-z", fontsize=9); ax.tick_params(labelsize=8)
        ax=axes[r,1]
        for v in A:
            ref=P.REFS[i][v]
            if ref is not None: rc=P.center(ref); ax.plot(np.linspace(0,1,len(rc)),rc,color=col[v],lw=2,label=f"{v}: {x['patterns'][v]}")
        ax.set_title("references", fontsize=11, loc="left"); ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01,0.5)); ax.tick_params(labelsize=8)
    for ax in axes[-1]: ax.set_xlabel("normalized time within phrase", fontsize=9)
    from matplotlib.lines import Line2D as _L
    fig.legend(handles=[_L([0],[0],color="0.6",lw=0.8,label="Kashiwabara speakers (8)")]+[_L([0],[0],color=col[v],lw=2,label=f"author: {v.capitalize()}") for v in A],loc="lower center",ncol=5,fontsize=8,frameon=False,bbox_to_anchor=(0.5,-0.005))
    fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig(f"{OUT}/fig02_contours.pdf"); fig.savefig(f"{OUT}/fig02_contours.png",dpi=150)
# ---- fig03 axis (+ end-point groups when available)
R="results_znorm_track"; df=pd.read_csv(f"{R}/speaker_scores.csv"); K=df[df.role=="kashiwabara"]; I=df[df.role=="informant"]
EPS=endpoint_scores(); EPM=EPS[EPS.method=="f0dtw_sym"] if EPS is not None else None
if "3" in FIGS:
    if EPM is not None:
        fig,ax=plt.subplots(3,1,figsize=(6.5,7.4),gridspec_kw=dict(height_ratios=[1.5,1.6,1.4]),sharex=False)
        group_strip(ax[0],EPM)
        for _,r in I.iterrows(): ax[0].axvline(r.z_dT_minus_dK,color=col[r.intended],lw=1.5,alpha=0.8)
        ax[0].set_xlabel("axis coordinate  $D_{\\mathrm{Tokyo}}-D_{\\mathrm{Kansai}}$  (negative: closer to Tokyo reference)",fontsize=8)
        ax[0].set_title("(a) end-point test: speaker groups",fontsize=9,loc="left"); h,hist_ax,sc_ax=1,ax[1],ax[2]
    else:
        fig,ax=plt.subplots(2,1,figsize=(6.5,5.6),gridspec_kw=dict(height_ratios=[2,1.4])); hist_ax,sc_ax=ax[0],ax[1]
    hist_ax.hist(K.z_dT_minus_dK,bins=18,color="0.75",edgecolor="w"); hist_ax.axvline(0,color="k",lw=0.8,ls="--")
    for _,r in I.iterrows(): hist_ax.axvline(r.z_dT_minus_dK,color=col[r.intended],lw=2.5,label=f"author: {r.intended.capitalize()}")
    hist_ax.set_xlabel("axis coordinate  $D_{\\mathrm{Tokyo}}-D_{\\mathrm{Kansai}}$  (negative: closer to Tokyo reference)"); hist_ax.set_ylabel("Kashiwabara speakers"); hist_ax.legend(fontsize=8)
    if EPM is not None: hist_ax.set_title("(b) Kashiwabara speakers",fontsize=9,loc="left"); hist_ax.set_xlim(ax[0].get_xlim())
    sc_ax.scatter(K.z_dT_minus_dK, K.z_tarui-(K.z_tokyo+K.z_kansai)/2, s=20, c=[col[v] for v in K.z_nearest], alpha=0.8)
    if EPM is not None:
        N=EPM[EPM.group_en!="kashiwabara"]
        sc_ax.scatter(N.z_dT_minus_dK, N.z_tarui-(N.z_tokyo+N.z_kansai)/2, s=34, marker="^", c=[col[v] for v in N.z_nearest], edgecolor="k", lw=0.5, zorder=4)
    for _,r in I.iterrows(): sc_ax.scatter(r.z_dT_minus_dK, r.z_tarui-(r.z_tokyo+r.z_kansai)/2, s=180, marker="*", c=col[r.intended], edgecolor="k")
    sc_ax.axhline(0,color="k",lw=0.6,ls="--"); sc_ax.axvline(0,color="k",lw=0.6,ls="--")
    sc_ax.set_xlabel("axis coordinate"); sc_ax.set_ylabel("Tarui affinity\n$D_{Tarui}-\\frac{1}{2}(D_{Tokyo}+D_{Kansai})$")
    from matplotlib.lines import Line2D
    hs=[Line2D([0],[0],marker="o",color="w",markerfacecolor=col[v],label=f"nearest: {v}") for v in A]
    if EPM is not None: hs.append(Line2D([0],[0],marker="^",color="w",markerfacecolor="w",markeredgecolor="k",label="new speakers (2026)")); sc_ax.set_title("(c) Tarui affinity",fontsize=9,loc="left")
    sc_ax.legend(handles=hs,fontsize=7,loc="upper right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig03_axis.pdf"); fig.savefig(f"{OUT}/fig03_axis.png",dpi=150); print("fig03 saved", "with groups" if EPM is not None else "(Kashiwabara only)")
# ---- fig04 end-point test: proposed measure vs symbolic-reference baselines
if "4" in FIGS and EPS is not None:
    meths=[("f0dtw_sym","F0 DTW (proposed)"),("meanlevel_sym","Mean level"),("emd_sym","Distribution distance (EMD)")]
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.6),sharey=True)
    for k,(m,t) in enumerate(meths):
        group_strip(ax[k],EPS[EPS.method==m]); ax[k].set_title(t,fontsize=9); ax[k].set_xlabel("$D_{\\mathrm{Tokyo}}-D_{\\mathrm{Kansai}}$ (normalized)",fontsize=8)
        if k: ax[k].tick_params(labelleft=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig04_endpoint.pdf"); fig.savefig(f"{OUT}/fig04_endpoint.png",dpi=150); print("fig04 saved")
print("figs done")
