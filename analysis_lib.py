
import numpy as np, pandas as pd, glob, os, itertools
from scipy import stats
ORDER = ['Cleveland','Statlog Heart','Hepatitis','HCC','ILPD','Vertebral Col.','WDBC']
SELS = ['NoFS','IG','mRMR','L1','RF','SFS-SVM','bPSO-kNN']
CLFS = ['NB','kNN','SVM','LR','RF']
METRICS = ['acc','bacc','f1','recall','spec','auc','prauc']
def load(arm, ds=None):
    fs = sorted(glob.glob('chunks/%s__*.csv' % arm))
    df = pd.concat([pd.read_csv(f, dtype={'subset': str}) for f in fs], ignore_index=True)
    return df if ds is None else df[df.dataset.isin(ds)]
def fold_level(df, cols=METRICS+['n_sel']):
    """average over the five classifiers inside each fold, as in the paper's tables"""
    return df.groupby(['dataset','selector','fold'])[cols].mean().reset_index()
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m-r)*p[i]); adj[i] = min(1, run)
    return adj
def bh(p):
    p = np.asarray(p); o = np.argsort(p)[::-1]; m = len(p); adj = np.empty(m); run = 1
    for r, i in enumerate(o): k = m-r; run = min(run, p[i]*m/k); adj[i] = run
    return adj
def nb_tests(fl, metric='acc', margin=1.0):
    """Nadeau-Bengio corrected resampled t-test of each selector against NoFS, per dataset, in percentage points"""
    rows = []
    for d in ORDER:
        base = fl[(fl.dataset == d) & (fl.selector == 'NoFS')].sort_values('fold')[metric].values*100
        for s in SELS[1:]:
            x = fl[(fl.dataset == d) & (fl.selector == s)].sort_values('fold')[metric].values*100
            diff = x-base; J = len(diff); n_te_over_tr = 0.25   # 5-fold: test 1/5, train 4/5
            m = diff.mean(); v = diff.var(ddof=1); se = np.sqrt(max(v, 1e-12)*(1/J+n_te_over_tr))
            t = m/se; p = 2*stats.t.sf(abs(t), J-1); tcrit = stats.t.ppf(0.975, J-1)
            # TOST against +-margin points
            p_lo = stats.t.sf((m+margin)/se, J-1); p_hi = stats.t.cdf((m-margin)/se, J-1)
            rows.append(dict(dataset=d, selector=s, diff=m, se=se, ci_lo=m-tcrit*se, ci_hi=m+tcrit*se, p=p,
                             dz=m/np.sqrt(max(v, 1e-12)), tost_p=max(p_lo, p_hi)))
    r = pd.DataFrame(rows); r['p_holm'] = holm(r.p); r['p_bh'] = bh(r.p); r['equiv'] = r.tost_p < 0.05
    return r
def jaccard_and_ksm(sub, d):
    """sub: list of bit strings over folds. mean pairwise Jaccard and the Lustgarten-Kuncheva adjusted similarity"""
    B = np.array([[c == '1' for c in s] for s in sub]); J = []; K = []
    for i, j in itertools.combinations(range(len(B)), 2):
        a, b = B[i], B[j]; r = (a & b).sum(); u = (a | b).sum(); J.append(r/u if u else 1.0)
        ka, kb = a.sum(), b.sum(); den = min(ka, kb)-max(0, ka+kb-d)
        K.append((r-ka*kb/d)/den if den > 0 else np.nan)
    return np.mean(J), np.nanmean(K) if np.isfinite(K).any() else np.nan, int(np.isfinite(K).sum()), len(K)
def stability(df):
    rows = []
    one = df[df.clf == 'NB']
    for (d, s), g in one.groupby(['dataset','selector']):
        sub = g.sort_values('fold').subset.tolist(); jac, ksm, nk, npair = jaccard_and_ksm(sub, len(sub[0]))
        rows.append(dict(dataset=d, selector=s, jaccard=jac, kuncheva_adj=ksm, n_valid_pairs=nk, n_pairs=npair, mean_n=g.n_sel.mean()))
    return pd.DataFrame(rows)
def pivot(df, val, fmt=None):
    t = df.pivot(index='dataset', columns='selector', values=val).reindex(index=ORDER, columns=SELS); return t
