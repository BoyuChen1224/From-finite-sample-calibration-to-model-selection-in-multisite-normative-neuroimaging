"""Equal-site summaries. Inference uses the eight paired site effects."""
from collections import defaultdict
from itertools import permutations
import itertools
import numpy as np
from scipy.stats import t
from .design import S, CFG, METHOD, M, digest, check, near

def interval(values):
    v=np.array(values,dtype=float)
    check(v.shape==(8,) and np.isfinite(v).all(),'need eight sites')
    m=v.mean();sd=v.std(ddof=1);h=t.ppf(.975,7)*sd/np.sqrt(8)
    return dict(delta=m,sd=sd,median=np.median(v),minimum=min(v),maximum=max(v),
                below=int((v<0).sum()),zero=int((v==0).sum()),above=int((v>0).sum()),
                lo95=m-h,hi95=m+h)


def primary(v):
    v=np.array(v,dtype=float)
    ans=interval(v)
    rng=np.random.Generator(np.random.PCG64(int.from_bytes(digest('site-bootstrap'),'big')))
    idx=rng.integers(0,8,size=(CFG['bootstrap'],8))
    means=v[idx].mean(1)
    lo,hi=np.quantile(means,[.025,.975],method='linear')
    signs=np.array(list(itertools.product([-1,1],repeat=8)))
    flips=np.abs((signs*v).mean(1))
    count=int((flips>=abs(v.mean())-CFG['permutation_slack']).sum())
    return dict(**ans,boot_lo95=lo,boot_hi95=hi,flip_extreme=count,flip_total=256,flip_p=count/256)


def mc(d):
    check(d.shape[0]>1 and d.shape[1]==2,'paired modalities required')
    return d.mean(1).std(ddof=1)/np.sqrt(len(d))


def mechanism(choice,cr):
    diff=cr[:,4]-cr[:,5]
    dis=choice[:,0]!=choice[:,1]
    check((diff[~dis]==0).all(),'agreement failed')
    return dict(disagreement=dis.mean(),conditional_delta=diff[dis].mean() if dis.any() else None,delta=diff.mean())

def average(x):
    return np.mean(x) if len(x) else None


def calc(tab,s,lab,z,regions,holdout_n):
    # Modality axis first; equal weights within a site. No pooling of site sizes.
    n=z['choice'].shape[1]
    diff=z['crps'][:,:,4]-z['crps'][:,:,5]
    for i,m in enumerate(M+['equal']):
        a={k:(v[i] if i<2 else v.reshape((-1,)+v.shape[2:])) for k,v in z.items()}
        c=a['crps'];ch=a['choice'];j=a['judge'];ct=a['counts']
        r=np.full(len(ch),regions[i]) if i<2 else np.repeat(regions,n)
        f=ct[:,:,3]/r[:,None];delta=c[:,4]-c[:,5]
        head=dict(layout=lab,site=s,modality=m)
        row=mechanism(ch,c)
        row.update(repeats=n,decisions=len(ch),holdout=holdout_n,
                   mcse=(0. if lab=='exact' else (diff[i].std(ddof=1)/np.sqrt(n) if i<2 else mc(diff.T))),
                   **{k:c[:,v].mean() for v,k in enumerate(METHOD)})
        row.update(nlpd_delta=(a['nlpd'][:,4]-a['nlpd'][:,5]).mean(),
                   g_tie=(np.sort(f,1)[:,-2]==f.max(1)).mean(),c_tie=(np.sort(j,1)[:,1]==j.min(1)).mean(),
                   gap_f=np.diff(np.sort(f,1)[:,-2:],axis=1).mean(),gap_crps=np.diff(np.sort(j,1)[:,:2],axis=1).mean(),
                   judge_to_holdout_winner_changed=(j.argmin(1)!=c[:,:3].argmin(1)).mean())
        for b,rule in enumerate(['G','C']):
            for k in range(3):
                row[rule+'_p_'+METHOD[k]]=(ch[:,b]==k).mean()
            row[rule+'_judge_crps']=j[np.arange(len(c)),ch[:,b]].mean()
            row[rule+'_holdout_minus_judge']=row[rule]-row[rule+'_judge_crps']
        row['weight_location']=a['diag'][:,4].mean()
        row['weight_logsd']=a['diag'][:,5].mean()
        tab['site_effects'].append({**head,**row})
        for k,name in enumerate(METHOD):
            idx=ch[:,k-4] if k>=4 else np.full(len(c),k)
            sub=dict(**head,strategy=name,crps=c[:,k].mean(),nlpd=a['nlpd'][:,k].mean(),
                     log_sd=a['logsd'][:,k].mean(),half_q2=a['halfq2'][:,k].mean())
            for t,field in enumerate(['mean_pass','sd_pass','coverage_pass','joint_pass']):
                sub[field]=np.mean(ct[np.arange(len(c)),idx,t]/r) if k!=3 else None
            sub['adapt_sd_median']=a['diag'][:,(k-1)*2].mean() if k in (1,2) else None
            sub['adapt_sd_q05']=a['diag'][:,(k-1)*2+1].mean() if k in (1,2) else None
            tab['strategy_scores'].append(sub)
        for k in range(3):
            for l in range(3):
                keep=(ch[:,0]==k)&(ch[:,1]==l)
                tab['transitions'].append(dict(**head,gate=METHOD[k],continuous=METHOD[l],
                    count=keep.sum(),frequency=keep.mean(),conditional_delta=average(delta[keep]),
                    contribution=delta[keep].sum()/len(c),judge_delta=average((j[:,k]-j[:,l])[keep]),
                    judge_pass_gap=average((f[:,k]-f[:,l])[keep])))
        for k in [4,5]:
            effect=c[:,k]-c[:,2];cost=c[:,2]-c[:,3];total=c[:,k]-c[:,3]
            near(effect+cost,total)
            tab['opportunity'].append(dict(**head,rule=METHOD[k],vs_M0=row[METHOD[k]]-row['M0'],
                vs_M1_5=row[METHOD[k]]-row['M1_5'],vs_M2_5=effect.mean(),extra_adaptation_gain=cost.mean(),vs_M2_15=total.mean()))
        if lab=='main':
            for order in permutations(range(3)):
                order=np.array(order)
                g=order[f[:,order].argmax(1)];b=order[j[:,order].argmin(1)]
                ii=np.arange(len(c))
                tab['tie_orders'].append(dict(**head,order='>'.join(METHOD[k] for k in order),
                    delta=(c[ii,g]-c[ii,b]).mean(),disagreement=(g!=b).mean()))
            indiv=a['individual_diff'].mean(0)
            near(indiv.mean(),delta.mean())
            loo=(len(indiv)*indiv.mean()-indiv)/(len(indiv)-1)
            tab['holdout_influence'].append(dict(**head,n=len(indiv),delta=indiv.mean(),
                    min_delete_one=loo.min(),max_delete_one=loo.max(),
                    max_abs_change=abs(loo-indiv.mean()).max(),strict_reversals=int((loo*indiv.mean()<0).sum())))
    return diff.mean(1)

def development_summary(tab,s,archives):
    for n in CFG['sizes']:
        groups=defaultdict(list)
        for b in range(CFG['outer']):
            lab=f'dev{n}_{b:02d}'
            choices=np.stack([a[lab+'_choice'] for a in archives])
            cr=np.stack([a[lab+'_crps'] for a in archives])
            diff=cr[:,:,4]-cr[:,:,5]
            dis=choices[:,:,0]!=choices[:,:,1]
            for i,m in enumerate(M+['equal']):
                d=diff[i] if i<2 else diff.mean(0)
                l=cr[i] if i<2 else cr.mean(0)
                row=dict(site=s,N=n,outer=b,modality=m,delta=d.mean(),mcse=d.std(ddof=1)/np.sqrt(len(d)),
                    disagreement=(dis[i] if i<2 else dis).mean(),
                    **dict(zip(METHOD,l.mean(0))),G_minus_M2_15=(l[:,4]-l[:,3]).mean(),C_minus_M2_15=(l[:,5]-l[:,3]).mean())
                groups[m].append(row)
                tab['development_splits'].append(row)
        for m,rows in groups.items():
            d=np.array([r['delta'] for r in rows]); q=np.quantile(d,[.25,.5,.75],method='linear')
            ms=np.mean([r['mcse']**2 for r in rows])
            tab['development_stability'].append(dict(site=s,N=n,modality=m,outer_draws=len(rows),mean=d.mean(),
                q25=q[0],median=q[1],q75=q[2],minimum=min(d),maximum=max(d),sd_outer=d.std(ddof=1),
                p_negative=(d<0).mean(),p_zero=(d==0).mean(),p_positive=(d>0).mean(),
                rms_inner_mcse=np.sqrt(ms),both_directions=int(min(d)<0<max(d))))


def summarize(tab):
    """Aggregate site rows after selection and independent scoring."""
    for m in M+['equal']:
        def subset(name,layout='main'):
            return [r for r in tab[name] if r['modality']==m and r['layout']==layout]
        ss=subset('site_effects')
        check([r['site'] for r in ss]==S,'ordering')
        v=np.array([r['delta'] for r in ss]);p=np.mean([r['disagreement'] for r in ss])
        if m=='equal':
            tab['primary'].append(dict(contrast='G-C',endpoint='CRPS',n_sites=8,**primary(v),
                mcse=np.linalg.norm([r['mcse'] for r in ss])/8))
        sums={k:np.mean([r[k] for r in ss]) for k in ss[0] if k not in
              ('layout','site','modality','repeats','decisions','holdout','conditional_delta','mcse')}
        tab['summary'].append(dict(modality=m,**sums,conditional_delta=v.mean()/p if p else None,mcse=np.linalg.norm([r['mcse'] for r in ss])/8))
        for k in METHOD:
            sub=[r for r in subset('strategy_scores') if r['strategy']==k]
            tab['strategy_means'].append(dict(modality=m,strategy=k,**{x:np.mean([r[x] for r in sub]) if sub[0][x] is not None else None for x in sub[0] if x not in ('site','strategy','layout','modality')}))
        for k in ['G','C']:
            for base in METHOD[:4]:
                d=[r[k]-r[base] for r in ss]
                tab['contrasts'].append(dict(modality=m,contrast=k+'-'+base,role='key_secondary' if base=='M2_15' and m=='equal' else 'descriptive',**interval(d)))
        for name,vec in [('G-C',v),('M2_5-M2_15',[r['M2_5']-r['M2_15'] for r in ss]),('G-C_NLPD',[r['nlpd_delta'] for r in ss])]:
            tab['contrasts'].append(dict(modality=m,contrast=name,role='primary' if name=='G-C' and m=='equal' else 'descriptive',**interval(vec)))
        for k in METHOD[:3]:
            for l in METHOD[:3]:
                rows=[r for r in subset('transitions') if r['gate']==k and r['continuous']==l]
                freq=np.mean([r['frequency'] for r in rows]);cont=np.mean([r['contribution'] for r in rows])
                tab['transition_means'].append(dict(modality=m,gate=k,continuous=l,frequency=freq,conditional_delta=cont/freq if freq else None,contribution=cont))
        for i,s in enumerate(S):
            tab['leave_site_out'].append(dict(modality=m,omitted=s,site_delta=v[i],remaining_n=7,delta=np.delete(v,i).mean(),shift=np.delete(v,i).mean()-v.mean()))
        ex={r['site']:r for r in subset('site_effects','exact')}
        ve=np.array([ex.get(r['site'],r)['delta'] for r in ss])
        tab['exhaustive_replacement'].append(dict(modality=m,main=v.mean(),shift=ve.mean()-v.mean(),**interval(ve)))
        for order in sorted(set(r['order'] for r in subset('tie_orders'))):
            rows=[r for r in subset('tie_orders') if r['order']==order]
            tab['tie_means'].append(dict(modality=m,order=order,delta=np.mean([r['delta'] for r in rows]),disagreement=np.mean([r['disagreement'] for r in rows])))
    return dict(tab)
