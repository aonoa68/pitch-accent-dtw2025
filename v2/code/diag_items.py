import os, sys, json, numpy as np, pandas as pd
sys.argv=[sys.argv[0]]
import place_items as P
A=P.A
it=pd.read_csv('results_center/item_distances.csv'); spk=pd.read_csv('results_center/speaker_placements.csv')
kash=it[~it.file.isin(P.INFORMANT)]
print('=== per-item nearest distribution over 68 Kashiwabara speakers, with patterns ===')
rows=[]
for x in P.USED:
    sub=kash[kash.item==x['i']]; vc=sub.nearest.value_counts(normalize=True)
    pat=x['patterns']
    rows.append(dict(item=x['romaji'],n=len(sub),tokyo=round(vc.get('tokyo',0),2),kansai=round(vc.get('kansai',0),2),tarui=round(vc.get('tarui',0),2),kago=round(vc.get('kagoshima',0),2),
                     pT=pat['tokyo'],pK=pat['kansai'],pTa=pat['tarui'],distinct=len({pat['tokyo'],pat['kansai'],pat['tarui']}),
                     tarui_inf=it[(it.file=='tarui.WAV')&(it.item==x['i'])].nearest.values[0] if len(it[(it.file=='tarui.WAV')&(it.item==x['i'])]) else None))
print(pd.DataFrame(rows).to_string(index=False))
# z range inside items
files=sorted(set(kash.file))[:68]
rng=[];
for f in files:
    tr=P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
    for k,z in tr.items():
        if z is not None: v=z[np.isfinite(z)]; rng.append((v.max()-v.min(), v.mean(), v.std()))
rng=np.array(rng); print('\nspeaker item tracks (MAD-z): range median %.2f, mean-of-means %.2f, std median %.2f'%(np.median(rng[:,0]),rng[:,1].mean(),np.median(rng[:,2])))
print('reference tracks: range', {v:round(float(np.ptp(P.REFS[0][v])),2) for v in A}, 'for konnichiwa; ref std (LHHHH):', round(float(P.REFS[0]['tokyo'].std()),2))
# plot 3 items: 6 speakers + refs
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
pick=[0,5,25,21]  # konnichiwa, sokowa, itsuka, nakigoega
fig,axes=plt.subplots(len(pick),2,figsize=(11,3*len(pick)))
col=dict(tokyo='tab:blue',kansai='tab:red',tarui='tab:green',kagoshima='tab:purple')
for r,i in enumerate(pick):
    x=[u for u in P.USED if u['i']==i][0]
    ax=axes[r,0]
    for f in files[:8]:
        tr=P.extract(f"{P.args.audio_dir}/{f}", P.item_spans(f"{P.args.align_dir}/{os.path.splitext(f)[0]}.csv"))
        z=tr[i]
        if z is not None: ax.plot(np.linspace(0,1,len(z)),z,color='0.5',lw=0.8)
    for nm,v in P.INFORMANT.items():
        tr=P.extract(f"{P.args.audio_dir}/{nm}", P.item_spans(f"{P.args.align_dir}/{v}.csv")); z=tr[i]
        if z is not None: ax.plot(np.linspace(0,1,len(z)),z,color=col[v],lw=2,label=f'informant {v}')
    ax.set_title(f"{x['romaji']}: 8 Kashiwabara speakers (grey) + informants"); ax.set_ylabel('MAD-z'); ax.legend(fontsize=7)
    ax=axes[r,1]
    for v in A:
        ref=P.REFS[i][v]
        if ref is not None: ax.plot(np.linspace(0,1,len(ref)),ref,color=col[v],lw=2,label=f"{v} {x['patterns'][v]}")
    ax.set_title('symbolic references'); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig('results_center/diag_items.png',dpi=130); print('plot saved')
