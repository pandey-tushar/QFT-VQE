# -*- coding: utf-8 -*-
"""Figures for the archival report. Every panel is drawn from committed data only."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np, os, json
R="/private/tmp/claude-501/-Users-t/174bfcbe-a096-4b01-b840-32b8dffc46fd/scratchpad/QFTVQE"; os.chdir(R)
OUT="Complete_Experimental_Report_2026-09-21/figures"; os.makedirs(OUT,exist_ok=True)
D="2D Experiments/results/"
plt.rcParams.update({"font.size":8,"figure.dpi":160,"savefig.bbox":"tight","axes.grid":True,
                     "grid.alpha":.3,"grid.linewidth":.4})
def save(fig,n): fig.savefig(f"{OUT}/{n}.pdf"); fig.savefig(f"{OUT}/{n}.png"); plt.close(fig); print("  wrote",n)
rng=np.random.default_rng(3)
def boot(x,n=4000):
    x=np.asarray(x,float); b=rng.choice(x,(n,len(x)),replace=True); m=np.median(b,axis=1)
    return np.percentile(m,2.5),np.percentile(m,97.5)

fb=pd.read_csv('results/full_benchmark_raw.csv')
# R1: distribution of rel_error by method (full_benchmark)
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
order=['Standard','QFT-Only-Before','QFT-Only-After','QFT-Sandwich']
dat=[fb[fb.method==m].rel_error_pct.values for m in order]
ax[0].boxplot(dat,labels=[o.replace('QFT-','') for o in order],showfliers=False,widths=.6)
ax[0].set_ylabel('rel. error (%)'); ax[0].set_title('EXP-001 error by transform arm (n=3769)')
ax[0].tick_params(axis='x',rotation=20)
for i,m in enumerate(order):
    lo,hi=boot(dat[i]); med=np.median(dat[i])
    ax[1].errorbar(med,i,xerr=[[med-lo],[hi-med]],fmt='o',ms=4,capsize=3,color='k')
ax[1].set_yticks(range(len(order))); ax[1].set_yticklabels([o.replace('QFT-','') for o in order])
ax[1].set_xlabel('median rel. error (%) with 95% bootstrap CI'); ax[1].set_title('Medians overlap')
ax[1].set_ylim(-.6,len(order)-.4); ax[1].invert_yaxis()
save(fig,'R1_fullbench_by_method')

# R2: paired win-rate / Cliff's delta forest (full_benchmark + aqft_quick_v2)
st=json.load(open('Complete_Experimental_Report_2026-09-21/data/stats_1d.json'))
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
for a,(tag,title) in zip(ax,[('full_benchmark','EXP-001 (n=3769, 5 models, 3 optimizers)'),
                             ('aqft_quick_v2','EXP-007 (n=330, 3 models, L-BFGS-B)')]):
    p=st['marginals'][tag]['paired_vs_standard']; ks=list(p.keys())
    y=np.arange(len(ks))
    med=[p[k]['median_delta_pp'] for k in ks]
    lo=[p[k]['ci'][0] for k in ks]; hi=[p[k]['ci'][1] for k in ks]
    a.errorbar(med,y,xerr=[np.array(med)-np.array(lo),np.array(hi)-np.array(med)],
               fmt='s',ms=4,capsize=3,color='#1f4e79')
    a.axvline(0,color='crimson',lw=1,ls='--')
    a.set_yticks(y); a.set_yticklabels([k.replace('-a05','').replace('QFT-','') for k in ks],fontsize=6.5)
    a.set_xlabel('paired median $\\Delta$ vs Standard (pp)\n(negative favours the transform)')
    a.set_title(title,fontsize=7.5); a.set_ylim(-.7,len(ks)-.3); a.invert_yaxis()
save(fig,'R2_paired_forest')

# R3: the theta=0 reference structure
se=pd.read_csv('results/start_error_1d.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
sub=se[se.dataset=='full_benchmark']
for m,c in zip(order,['k','#1f77b4','#d62728','#2ca02c']):
    v=sub[sub.method==m].rel_ref
    ax[0].hist(v,bins=60,histtype='step',label=m,color=c,lw=1.2)
ax[0].set_xlabel(r'$\mathrm{rel\_ref}$: relative error of the $\theta=0$ reference')
ax[0].set_ylabel('runs'); ax[0].legend(fontsize=6); ax[0].set_title('Only two distinct reference states')
g=sub.groupby('method')[['rel_ref','rel_final']].median()
for m,c in zip(order,['k','#1f77b4','#d62728','#2ca02c']):
    s=sub[sub.method==m]
    ax[1].scatter(s.rel_ref,s.rel_final.clip(lower=1e-6),s=3,alpha=.25,color=c,label=m,edgecolors='none')
ax[1].set_xscale('log'); ax[1].set_yscale('log')
ax[1].set_xlabel('rel_ref (start, $\\theta=0$)'); ax[1].set_ylabel('rel_final')
ax[1].set_title(r'$\rho$=+0.445 (L-BFGS-B), $-$0.023 (SPSA)',fontsize=7.5)
ax[1].legend(fontsize=6,markerscale=3)
save(fig,'R3_reference_structure')

# R4: 2D phase1 + stateprep -- the decisive pair
h=pd.read_csv(D+'phase1_hubbard.csv'); sp=pd.read_csv(D+'stateprep_hubbard.csv')
fig,ax=plt.subplots(1,3,figsize=(9.6,2.9))
for arm,mk in zip(['none','FFFT-Sandwich','FFFT-Before','QFT-Before','FFFT-After'],['o','s','^','v','D']):
    g=h[h.arm==arm].groupby('U').rel_error.median()
    ax[0].plot(g.index,g.values,mk+'-',ms=4,lw=1.1,label=arm)
ax[0].set_yscale('log'); ax[0].set_xlabel('$U/t$'); ax[0].set_ylabel('median rel. error')
ax[0].set_title('EXP-018 Hubbard 2$\\times$3: no arm beats "none"',fontsize=7.5); ax[0].legend(fontsize=6)
for arm,mk in zip(['hf','neel','product','random'],['o','s','^','v']):
    g=sp[sp.arm==arm].groupby('U').rel_error.median()
    ax[1].plot(g.index,g.values,mk+'-',ms=4,lw=1.1,label=arm)
ax[1].set_yscale('log'); ax[1].set_xlabel('$U/t$'); ax[1].set_ylabel('median rel. error')
ax[1].set_title('EXP-020: reference alone spans 3 decades',fontsize=7.5); ax[1].legend(fontsize=6)
ax[2].scatter(sp.rel_init,sp.rel_error.clip(lower=1e-15),s=6,alpha=.5,c=sp.U,cmap='viridis')
ax[2].set_xscale('log'); ax[2].set_yscale('log')
ax[2].set_xlabel('rel_init ($\\theta=0$ reference)'); ax[2].set_ylabel('rel_error (final)')
ax[2].set_title(r'EXP-020: $\rho=+0.764$, $p=1.1\times10^{-58}$',fontsize=7.5)
save(fig,'R4_2D_reference_dominates')

# R5: shot noise -- the project's strongest positive result
sn=pd.read_csv('results/quiver_shotnoise_raw.csv'); qv=pd.read_csv('results/quiver_validation_raw.csv')
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9))
ops=['QUIVER','COBYLA','L_BFGS_B']
ax[0].boxplot([sn[sn.optimizer==o].rel_error_pct.values for o in ops],labels=ops,showfliers=True,widths=.6)
ax[0].set_ylabel('rel. error (%)'); ax[0].set_title('EXP-008: 1024 shots, n=4 (n=180)',fontsize=7.5)
ops2=['QUIVER','L_BFGS_B']
ax[1].boxplot([qv[qv.optimizer==o].rel_error_pct.values for o in ops2],labels=ops2,showfliers=True,widths=.5)
ax[1].set_ylabel('rel. error (%)'); ax[1].set_title('EXP-009: noiseless (n=130) -- advantage reverses',fontsize=7.5)
save(fig,'R5_shotnoise')

# R6: completeness map of full_benchmark
d=pd.read_csv('results/full_benchmark.csv')
import itertools, collections
facs=['model','method','optimizer','ansatz','n_sites']
lv={f:sorted(d[f].unique(),key=str) for f in facs}
have=set(map(tuple,d[facs].values))
fig,axs=plt.subplots(1,5,figsize=(11,2.6),sharey=True)
for k,size in enumerate(lv['n_sites']):
    M=np.zeros((len(lv['model']),len(lv['method'])*len(lv['optimizer'])*len(lv['ansatz'])))
    cols=[]
    j=0
    for me,op,an in itertools.product(lv['method'],lv['optimizer'],lv['ansatz']):
        for i,mo in enumerate(lv['model']):
            M[i,j]=1 if (mo,me,op,an,size) in have else 0
        cols.append(f"{me[:3]}/{op[:3]}/{an[:3]}"); j+=1
    axs[k].imshow(M,aspect='auto',cmap='RdYlGn',vmin=0,vmax=1)
    axs[k].set_title(f'n={size}  ({int(M.sum())}/{M.size})',fontsize=7.5)
    axs[k].set_xticks([]); axs[k].set_yticks(range(len(lv['model'])))
    if k==0: axs[k].set_yticklabels(lv['model'],fontsize=6.5)
fig.suptitle('EXP-001 coverage: green = condition present. The configured grid is sizes 4--10 (complete); n=12 is a beyond-config extension, TightBinding only',fontsize=8)
save(fig,'R6_completeness_map')

# R7: chronology
ev=[("2026-05-11","EXP-001..005 framework + first 1D campaigns",1),
    ("2026-05-25","EXP-006 aqft_quick",1),("2026-06-09","EXP-012 literature baselines",2),
    ("2026-06-12","EXP-008 shot noise; QUIVER/FFFT/HVA added; HPC configs",1),
    ("2026-07-11","FracQFT inverse fix (018d224e)",3),
    ("2026-07-17","EXP-014 FFFT-vs-QFT diagnostic; 2D plan",2),
    ("2026-07-19","EXP-015/016 phase 0-1; EXP-013 1D report",2),
    ("2026-07-25","EXP-017 matched-reference rerun",2),
    ("2026-07-29","EXP-018 phase 1 full (375 runs)",2),
    ("2026-08-08","EXP-019 phase 2 spin (partial)",2),
    ("2026-09-13","EXP-007 rerun; EXP-009; EXP-011 start-error; EXP-020",1),
    ("2026-09-14","EXP-010 init_small; Neel arm; EXP-021 paper",1)]
fig,ax=plt.subplots(figsize=(9.6,2.6))
xs=[pd.Timestamp(e[0]) for e in ev]
cols={1:'#1f4e79',2:'#c0504d',3:'#7f7f7f'}
for (d0,lab,who),x in zip(ev,xs):
    ax.plot([x,x],[0,1],color=cols[who],lw=1.4)
    ax.text(x,1.05,lab,rotation=32,fontsize=5.6,ha='left',va='bottom',color=cols[who])
ax.set_ylim(0,3.4); ax.set_yticks([]); ax.set_xlabel('commit date (git author date)')
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([],[],color=cols[1],label='Tushar Pandey'),
                   Line2D([],[],color=cols[2],label='Oussema-t'),
                   Line2D([],[],color=cols[3],label='code fix')],fontsize=6,loc='upper left')
ax.set_title('Project chronology, 2026-05-11 to 2026-09-14 (87 commits)',fontsize=8)
save(fig,'R7_chronology')
print("figures complete")
