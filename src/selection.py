"""Select on ten local controls and evaluate fixed predictions on separate controls."""
import numpy as np
from scipy.special import ndtr, digamma, polygamma
from .design import CFG, check

def affine(x,priors):
    # x: batch x controls x brain regions. Return M1, M2 locations and scales.
    m=x.shape[1]
    u=x.mean(1)
    v=x.var(1,ddof=1)
    check(np.all(v>0) and np.isfinite(v).all(),'nonpositive adaptation variance')
    loc,tau,scale,omega=priors
    nu=m-1
    w=tau/(tau+v/m)
    g=omega/(omega+polygamma(1,nu/2)/4)
    b=(digamma(nu/2)+np.log(2.)-np.log(nu))/2
    return u,np.sqrt(v),loc+w*(u-loc),np.exp(scale+g*(np.log(np.sqrt(v))-b-scale)),w,g


def loss(x,mu,sd,extra=False):
    check((sd>0).all() and np.isfinite(sd).all(),'invalid scale')
    q=(x-mu[:,None,:])/sd[:,None,:]
    cr=(sd[:,None,:]*(q*(2*ndtr(q)-1)+np.sqrt(2/np.pi)*np.exp(-.5*q*q)-1/np.sqrt(np.pi))).mean(-1)
    check(np.isfinite(cr).all(),'invalid score')
    if not extra: return cr,q
    ls=np.log(sd).mean(-1)
    sq=(q*q).mean((1,2))*.5
    return cr,ls+sq+np.log(2*np.pi)/2,ls,sq


def gate(q):
    check(q.shape[1]==10,'judge n')
    a,l,h,c,d=CFG['gate']
    z=q.mean(1)
    s=q.std(1,ddof=1)
    k=(abs(q)<=1.96).sum(1)
    u=abs(z)<=a
    v=(s>=l)&(s<=h)
    w=(k>=c)&(k<=d)
    return np.stack([f.sum(1) for f in [u,v,w,u&v&w]],axis=-1)


def generate(x,pri,idx):
    a=x[idx[:,:5]]
    j=x[idx[:,5:]]
    u,v,l,g,w,t=affine(a,pri)
    _,_,l15,g15,_,_=affine(x[idx],pri)
    par=np.stack((u,v,l,g,l15,g15),1)
    c=[]; counts=[]
    for mu,sd in [(np.zeros_like(u),np.ones_like(u)),(u,v),(l,g)]:
        cr,q=loss(j,mu,sd)
        c.append(cr.mean(1));counts.append(gate(q))
    counts=np.stack(counts,1)
    c=np.stack(c,1)
    choice=np.stack((counts[:,:,3].argmax(1),c.argmin(1)),1)
    # median, 5% quantile of marginal SD, and mean shrinkage data weights
    diag=np.column_stack((np.median(v,1),np.quantile(v,.05,axis=1),np.median(g,1),
                          np.quantile(g,.05,axis=1),w.mean(1),np.broadcast_to(t,u.shape).mean(1)))
    return dict(par=par,counts=counts,judge=c,choice=choice,diag=diag)


def select(pool,pri,idx,chunk=40):
    check(idx.ndim==2 and idx.shape[1]==15 and np.all(np.diff(np.sort(idx,axis=1),axis=1)>0),'duplicate or malformed roles')
    check(idx.min()>=0 and idx.max()<len(pool),'outside decision pool')
    pieces=[generate(pool,pri,idx[i:i+chunk]) for i in range(0,len(idx),chunk)]
    return {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}


def project(a,j):
    return np.concatenate([a,a[np.arange(len(j))[:,None],j]],axis=1)


def evaluate(h,par,choice,chunk=32):
    check(len(h)>0 and np.isfinite(h).all(),'validation input')
    arrays=[[],[],[],[]]
    for i in range(0,len(par),chunk):
        p=par[i:i+chunk]
        tmp=[[],[],[],[]]
        for mu,sd in [(np.zeros_like(p[:,0]),np.ones_like(p[:,0]))]+[(p[:,k],p[:,k+1]) for k in [0,2,4]]:
            for buf,val in zip(tmp,loss(h[None,:,:],mu,sd,True)):buf.append(val)
        for a,b in zip(arrays,tmp): a.append(np.stack(b,1))
    cr,nl,ls,sq=[project(np.concatenate(buf),choice) for buf in arrays]
    same=choice[:,0]==choice[:,1]
    check(np.array_equal(cr[same,4],cr[same,5]),'agreement must give exact zero')
    diff=cr[:,4]-cr[:,5]
    return dict(crps=cr.mean(2),nlpd=nl,logsd=ls,halfq2=sq,individual_diff=diff)
