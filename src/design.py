"""Shared study constants and deterministic allocation functions."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / 'configs'
CFG = json.loads((CONFIG / 'design.json').read_text())
ALL_SITES = tuple(f'IS{i:03d}' for i in range(1, 24))
S = [ALL_SITES[i-1] for i in CFG['target_ordinals']]
DEVELOPMENT = [s for s in ALL_SITES if s not in S]
M = CFG['modalities']
METHOD = CFG['methods']
PKEY = ['location_prior_mean', 'location_prior_tau2', 'log_scale_prior_mean', 'log_scale_prior_tau2']

def check(v, msg):
    if not v:
        raise ValueError(msg)

def near(a, b, why='inconsistent values'):
    check(np.allclose(a, b, rtol=CFG['rtol'], atol=CFG['atol'], equal_nan=False), why)

def holdout(n):
    """Reserve up to half the site, retaining at least 15 for local use."""
    check(n >= 17, 'insufficient local controls')
    return min(n // 2, n - 15)

def digest(*fields):
    return hashlib.sha256('|'.join(map(str,[CFG['id'],CFG['seed'],*fields])).encode('utf-8')).digest()


def rank(ids,phase,s,n=0,b=0,t=0):
    head=hashlib.sha256(('|'.join(map(str,[CFG['id'],CFG['seed'],phase,s,n,b,t]))+'|').encode('utf8'))
    def key(i):
        h=head.copy()
        h.update(str(ids[i]).encode('utf8'))
        return h.digest(), str(ids[i])
    return np.array(sorted(range(len(ids)),key=key),dtype='i4')


def roles(ids,s,n=0,b=0):
    return np.stack([rank(ids,'role',s,n,b,t)[:15] for t in range(CFG['repeats'])])


def exact():
    return np.array([list(x)+[i for i in range(15) if i not in x] for x in combinations(range(15),5)],dtype='i4')


def layouts(ids,s):
    if s in S:
        a=rank(ids,'outer',s)
        h=holdout(len(ids))
        pool=a[h:]
        yield 'main',pool,a[:h],roles(ids[pool],s)
        if len(pool)==15:
            check(len(pool)==15,'exact pool')
            yield 'exact',pool,a[:h],exact()
    else:
        a=rank(ids,'dev27',s)[:27]
        for n in CFG['sizes']:
            for b in range(CFG['outer']):
                seq=a[rank(ids[a[:n]],'devouter',s,n,b)]
                pool=seq[:15]
                yield f'dev{n}_{b:02d}',pool,seq[15:],roles(ids[pool],s,n,b)

def site_seed(site: str, repeat: int, base: int = 20260911) -> int:
    if site not in ALL_SITES or not 0 <= repeat < 200:
        raise ValueError("site/repeat outside frozen historical domain")
    return int(base + 1009 * int(site[2:]) + repeat)


def sample_indices(site: str, repeat: int, n_hc: int, max_adaptation: int) -> tuple[np.ndarray, np.ndarray]:
    if n_hc < 10 + max_adaptation:
        raise ValueError("site lacks HC for requested budget")
    order = np.random.default_rng(site_seed(site, repeat)).permutation(n_hc)
    test = order[:10]
    adaptation = order[10:10 + max_adaptation]
    if np.intersect1d(test, adaptation).size:
        raise AssertionError("test/adaptation leakage")
    return test, adaptation
