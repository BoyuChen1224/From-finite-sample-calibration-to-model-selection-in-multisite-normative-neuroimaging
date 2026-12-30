"""Exploratory refitting with unchanged original draws and decisions."""
import numpy as np
from scipy.stats import t as student
from scipy.special import ndtr
from .design import CFG as DESIGN, S, M, check, near

CFG = DESIGN['refit']
P = CFG['strategies']
N = DESIGN['repeats']
LAB = M + ['equal']
MET = CFG['metrics']


def refit(pool, idx, choice):
    """M1 uses all 15. Reuse the paired direct M2(15) and keep M0 unchanged."""
    check(idx.shape == (N, 15) and choice.shape == (N, 2), 'inconsistent draws')
    check(idx.min() >= 0 and idx.max() < len(pool) and
          np.all(np.diff(np.sort(idx, axis=1), axis=1) > 0), 'invalid roles')
    check(choice.min() >= 0 and choice.max() <= 2, 'invalid choices')
    full = pool[idx]
    params = np.stack([full.mean(axis=1), full.std(axis=1, ddof=1)], axis=1)
    check(np.isfinite(params).all() and (params[:, 1] > 0).all(), 'invalid M1(15)')
    return dict(m1=params, choice=choice.copy(), refit=np.take(CFG['refit_source_columns'], choice))


def losses(h,mu,sigma):
    check(np.isfinite(h).all() and np.all(sigma>0),'scoring domain')
    out=[]
    for i in range(0,N,CFG['chunk']):
        j=i+CFG['chunk']
        s=sigma[i:j,None,:]
        q=(h[None,:,:]-mu[i:j,None,:])/s
        cr=s*(q*(2*ndtr(q)-1)+np.sqrt(2/np.pi)*np.exp(-.5*q*q)-1/np.sqrt(np.pi))
        nl=np.log(s)+.5*q*q+.5*np.log(2*np.pi)
        out.append(np.stack([cr.mean(2).mean(1),nl.mean(2).mean(1)],axis=1))
    a=np.concatenate(out)
    check(np.isfinite(a).all(),'score not finite')
    return a

def score(h, f, evaluated, choice):
    """Append M1(15), C_refit and G_refit in that order."""
    check(np.array_equal(choice, f['choice']), 'selection changed')
    old = np.stack([evaluated['crps'], evaluated['nlpd']], axis=2)
    m1 = losses(h, f['m1'][:, 0], f['m1'][:, 1])
    a = np.concatenate([old, m1[:, None, :]], axis=1)
    return np.concatenate([a, a[np.arange(N)[:, None], f['refit'][:, ::-1]]], axis=1)


def stats(v):
    n=len(v)
    check(n in [7,8],'site count')
    avg=np.mean(v)
    sd=np.std(v,ddof=1)
    margin=student.ppf(.975,n-1)*sd/np.sqrt(n)
    return dict(n_sites=n,df=n-1,delta=avg,sd=sd,median=np.median(v),minimum=min(v),maximum=max(v),
                negative=int((v<0).sum()),zero=int((v==0).sum()),positive=int((v>0).sum()),
                lo95=avg-margin,hi95=avg+margin)


def build(loss,choice,design):
    tables={t:[] for t in ('design','strategy_scores','site_effects','contrasts','leave_site_out',
                           'contributions','decomposition','structural_zeros','transitions')}
    for j,s in enumerate(S):
        tables['design'].append(dict(site=s,layout='main',pool=design[s][0],holdout=design[s][1],
                    repeats=N,modalities=2,pairs=400,adapt=5,selection=10,full_budget=15,paired=True))
    for e,endpoint in enumerate(MET):
        for d,mod in enumerate(LAB):
            ix=slice(d,d+1) if d<2 else slice(None)
            z=loss[:,ix,:,:,e]
            ch=choice[:,ix]
            head=dict(endpoint=endpoint,modality=mod)
            # Paired site estimates and MCSE, retaining within-replicate modality covariance.
            for i,(left,right) in enumerate(CFG['contrasts']):
                label=left+'-'+right
                level='core_exploratory' if [mod,endpoint,label]==CFG['core'] else ('reference' if i==5 else 'auxiliary')
                x=z[:,:,:,P.index(left)]-z[:,:,:,P.index(right)]
                paired=x.mean(axis=1)
                v=paired.mean(1)
                mc=paired.std(axis=1,ddof=1)/np.sqrt(N)
                h=dict(**head,contrast=label,role=level)
                tables['contrasts'].append(dict(**h,**stats(v),allocation_mcse=np.linalg.norm(mc)/8))
                for j,s in enumerate(S):
                    a=x[j]
                    tables['site_effects'].append(dict(**h,site=s,delta=v[j],allocation_mcse=mc[j],pairs=a.size,
                         neg_pairs=int((a<0).sum()),zero_pairs=int((a==0).sum()),pos_pairs=int((a>0).sum())))
                    sub=stats(np.delete(v,j))
                    tables['leave_site_out'].append(dict(**h,omitted=s,site_delta=v[j],**sub,shift=sub['delta']-v.mean()))
            for j,s in enumerate(S+['all']):
                a=z if j==8 else z[j]
                c=ch if j==8 else ch[j]
                a=a.reshape(-1,9)
                c=c.reshape(-1,2)
                total=len(c)
                h=dict(**head,site=s)
                for i,p in enumerate(P):
                    tables['strategy_scores'].append(dict(**h,strategy=p,loss=a[:,i].mean(),pairs=total))
                equal=c[:,0]==c[:,1]
                diff=a[:,8]-a[:,7]
                orig=a[:,4]-a[:,5]
                check(np.all(diff[equal]==0) and np.all(orig[equal]==0),'same decision zero')
                for g in range(3):
                    for k in range(3):
                        cond=(c[:,0]==g)&(c[:,1]==k)
                        tables['transitions'].append(dict(**h,G_choice=P[g],C_choice=P[k],count=int(cond.sum()),
                             frequency=cond.mean(),conditional_old=orig[cond].mean() if cond.any() else None,
                             conditional_refit=diff[cond].mean() if cond.any() else None,
                             old_contribution=orig[cond].sum()/total,refit_contribution=diff[cond].sum()/total))
                for r,rule in enumerate(('G','C')):
                    b=a[:,4+r]
                    y=a[:,8-r]
                    k=c[:,r]
                    initial=b-a[:,3]
                    remaining=y-a[:,3]
                    change=y-b
                    near(initial,-change+remaining,'individual paired identity')
                    check((change[k==0]==0).all() and (remaining[k==2]==0).all(),'rule zeros')
                    h2=dict(**h,rule=rule)
                    pieces=[]
                    for code,group in enumerate(P[:3]+['total']):
                        mask=k==code if code<3 else np.ones(total,bool)
                        n=int(mask.sum())
                        contrib=remaining[mask].sum()/total
                        if code<3:
                            pieces.append(contrib)
                        tables['contributions'].append(dict(**h2,original_choice=group,count=n,denominator=total,
                            frequency=n/total,conditional_delta=remaining[mask].mean() if n else None,
                            contribution=contrib,zero_within=int((remaining[mask]==0).sum())))
                    near(sum(pieces),remaining.mean(),'contribution sum')
                    tables['decomposition'].append(dict(**h2,old_minus_direct=initial.mean(),
                         refit_minus_old=change.mean(),old_minus_refit=-change.mean(),
                         refit_minus_direct=remaining.mean(),identity_error=initial.mean()+change.mean()-remaining.mean()))
                    tables['structural_zeros'].append(dict(**h2,pairs=total,same_choice=int(equal.sum()),
                         old_rule_pair_zeros=int((orig==0).sum()),refit_rule_pair_zeros=int((diff==0).sum()),
                         M0_unchanged=int(((k==0)&(change==0)).sum()),M2_matches_direct=int(((k==2)&(remaining==0)).sum()),
                         total_unchanged=int((change==0).sum()),total_matches_direct=int((remaining==0).sum()),violations=0))
    return tables
