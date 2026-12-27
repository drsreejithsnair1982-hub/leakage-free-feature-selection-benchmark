
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import numpy as np, pandas as pd, zipfile, io, time, math, sys, warnings
from scipy.spatial.distance import cdist
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
import os
UP = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')).rstrip('/') + '/'

# ---------------------------------------------------------------- data
def load_all():
    D = {}
    c = pd.read_csv(UP+'processed.cleveland.data.csv', header=None, na_values='?')
    nm = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
    X = c.iloc[:, :13].copy(); X.columns = nm
    D['Cleveland'] = (X, (c.iloc[:, 13] > 0).astype(int).values, ['sex','cp','fbs','restecg','exang','thal'])
    z = zipfile.ZipFile(UP+'statlogheart.zip')
    s = pd.read_csv(io.BytesIO(z.read('heart.dat')), sep=r'\s+', header=None)
    X = s.iloc[:, :13].copy(); X.columns = nm
    D['Statlog Heart'] = (X, (s.iloc[:, 13] == 2).astype(int).values, ['sex','cp','fbs','restecg','exang','thal'])
    h = pd.read_csv(UP+'hepatitis.csv')
    y = (h['class'] == 'die').astype(int).values
    X = h.drop(columns='class').copy()
    X['sex'] = X['sex'].map({'male': 1, 'female': 0})
    for col in X.columns:
        if X[col].dtype in (object, bool): X[col] = X[col].map({'true': 1, 'false': 0, True: 1, False: 0})
    X = X.astype(float)
    binc = [c_ for c_ in X.columns if c_ not in ('age','bilirubin','alk_phosphate','sgot','albumin','protime')]
    D['Hepatitis'] = (X, y, binc)
    z = zipfile.ZipFile(UP+'hccsurvival.zip')
    t = pd.read_csv(io.BytesIO(z.read('hcc-survival/hcc-data.txt')), header=None, na_values='?')
    X = t.iloc[:, :49].copy(); X.columns = HCC_NAMES
    y = (t.iloc[:, 49] == 0).astype(int).values      # positive = dies within one year
    D['HCC'] = (X, y, HCC_CAT)
    z = zipfile.ZipFile(UP+'ilpd.zip')
    t = pd.read_csv(io.BytesIO(z.read('Indian Liver Patient Dataset (ILPD).csv')), header=None,
        names=['age','gender','TB','DB','alkphos','sgpt','sgot','TP','ALB','AG','label'], na_values='?')
    t['gender'] = t['gender'].map({'Male': 1, 'Female': 0})
    D['ILPD'] = (t.drop(columns='label').astype(float), (t['label'] == 1).astype(int).values, ['gender'])
    z = zipfile.ZipFile(UP+'vertebralcolumn.zip')
    t = pd.read_csv(io.BytesIO(z.read('column_2C.dat')), sep=r'\s+', header=None,
        names=['pelvic_incidence','pelvic_tilt','lumbar_lordosis','sacral_slope','pelvic_radius','degree_spondylolisthesis','cls'])
    D['Vertebral Col.'] = (t.drop(columns='cls'), (t['cls'] == 'AB').astype(int).values, [])
    D['Vertebral noDS'] = (t.drop(columns=['cls','degree_spondylolisthesis']), (t['cls'] == 'AB').astype(int).values, [])
    from sklearn.datasets import load_breast_cancer
    b = load_breast_cancer(as_frame=True)
    D['WDBC'] = (b.data.copy(), (1 - b.target.values).astype(int), [])
    return D
HCC_NAMES = ['Gender', 'Symptoms', 'Alcohol', 'HBsAg', 'HBeAg', 'HBcAb', 'HCVAb', 'Cirrhosis', 'Endemic', 'Smoking', 'Diabetes', 'Obesity', 'Hemochro', 'AHT', 'CRI', 'HIV', 'NASH', 'Varices', 'Spleno', 'PHT', 'PVT', 'Metastasis', 'Hallmark', 'Age', 'Grams/day', 'Packs/year', 'PS', 'Encephalopathy', 'Ascites', 'INR', 'AFP', 'Hemoglobin', 'MCV', 'Leucocytes', 'Platelets', 'Albumin', 'Total Bil', 'ALT', 'AST', 'GGT', 'ALP', 'TP', 'Creatinine', 'Nodules', 'Major Dim', 'Dir. Bil', 'Iron', 'Sat', 'Ferritin']
HCC_CAT = HCC_NAMES[:23]+['Encephalopathy','Ascites']

# ---------------------------------------------------------------- preprocessing
def prep_fit(X):
    med = np.nanmedian(X, axis=0); med = np.where(np.isnan(med), 0, med)
    Xi = np.where(np.isnan(X), med, X)
    mn = Xi.min(0); mx = Xi.max(0); rg = np.where(mx-mn == 0, 1, mx-mn)
    return med, mn, rg
def prep_apply(X, p, clip=True):
    med, mn, rg = p
    Z = (np.where(np.isnan(X), med, X)-mn)/rg
    return np.clip(Z, 0, 1) if clip else Z

# ---------------------------------------------------------------- SMOTE (Algorithm 2) and SMOTENC
def smote(X, y, rng, k=5, cat=None):
    cls, cnt = np.unique(y, return_counts=True)
    if len(cls) < 2: return X, y
    m = cls[np.argmin(cnt)]; nnew = cnt.max()-cnt.min()
    Xm = X[y == m]
    if nnew == 0 or len(Xm) < 2: return X, y
    k = min(k, len(Xm)-1)
    if cat is not None and cat.any():
        num = ~cat
        pen = np.median(Xm[:, num].std(0)) if num.any() else 1.0
        D = cdist(Xm[:, num], Xm[:, num], 'sqeuclidean') if num.any() else 0.0
        mism = (Xm[:, None, cat] != Xm[None, :, cat]).sum(2)
        D = D+(pen**2)*mism
    else:
        D = cdist(Xm, Xm, 'sqeuclidean')
    D = D+np.diag(np.full(len(Xm), np.inf))
    idx = np.argsort(D, axis=1, kind='stable')[:, :k]
    a = rng.integers(0, len(Xm), nnew); b = idx[a, rng.integers(0, k, nnew)]; g = rng.random((nnew, 1))
    Xs = Xm[a]+g*(Xm[b]-Xm[a])
    if cat is not None and cat.any():
        for j in np.where(cat)[0]:
            for r in range(nnew):
                vals, c_ = np.unique(Xm[idx[a[r], :], j], return_counts=True)
                Xs[r, j] = vals[np.argmax(c_)]
    return np.vstack([X, Xs]), np.concatenate([y, np.full(nnew, m)])

# ---------------------------------------------------------------- metrics
def mi_bits(a, b):
    ka = a.max()+1; kb = b.max()+1
    J = np.bincount(a*kb+b, minlength=ka*kb).reshape(ka, kb)/len(a)
    pa = J.sum(1, keepdims=True); pb = J.sum(0, keepdims=True)
    nz = J > 0
    return float((J[nz]*np.log2(J[nz]/(pa@pb)[nz])).sum())
def discretise(X, nb=10):
    out = np.zeros(X.shape, dtype=int)
    for j in range(X.shape[1]):
        e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, nb+1)[1:-1]))
        out[:, j] = np.searchsorted(e, X[:, j], side='right')
    return out
def bacc(y, p):
    s = []
    for c in (0, 1):
        m = y == c
        if m.sum(): s.append((p[m] == c).mean())
    return float(np.mean(s))

# ---------------------------------------------------------------- inner folds
def inner_folds(Xraw, Xp, y, seed, refit):
    out = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(Xp, y):
        if refit:
            pp = prep_fit(Xraw[a]); out.append((prep_apply(Xraw[a], pp), y[a], prep_apply(Xraw[b], pp), y[b]))
        else:
            out.append((Xp[a], y[a], Xp[b], y[b]))
    return out
def wrapper_scorer(folds, mk):
    cache = {}
    def score(S):
        key = tuple(sorted(S))
        if key not in cache:
            s = []
            for Xa, ya, Xb, yb in folds:
                s.append(bacc(yb, mk().fit(Xa[:, list(key)], ya).predict(Xb[:, list(key)])))
            cache[key] = float(np.mean(s))
        return cache[key]
    return score

# ---------------------------------------------------------------- selectors
def sel_none(ctx): return np.arange(ctx['d'])
def sel_ig(ctx, thr=0.05):
    Xd = discretise(ctx['Xp']); ig = np.array([mi_bits(Xd[:, j], ctx['y']) for j in range(ctx['d'])])
    S = np.where(ig >= thr)[0]
    return S if len(S) else np.array([int(np.argmax(ig))])
def sel_mrmr(ctx, frac=0.5):
    Xd = discretise(ctx['Xp']); d = ctx['d']; y = ctx['y']
    rel = np.array([mi_bits(Xd[:, j], y) for j in range(d)])
    k = max(1, math.ceil(d*frac)); S = [int(np.argmax(rel))]; red = {}
    def r(i, j):
        key = (min(i, j), max(i, j))
        if key not in red: red[key] = mi_bits(Xd[:, i], Xd[:, j])
        return red[key]
    while len(S) < k:
        best, bj = -1e9, None
        for j in range(d):
            if j in S: continue
            sc = rel[j]-np.mean([r(j, s) for s in S])
            if sc > best: best, bj = sc, j
        S.append(bj)
    return np.array(sorted(S))
def _l1(C):
    return LogisticRegression(penalty='l1', solver='liblinear', C=C, max_iter=1000)
def sel_l1(ctx):
    Cs = np.logspace(-2, 2, 9); best, bC = -1, 1
    for C in Cs:
        s = np.mean([(_l1(C).fit(Xa, ya).predict(Xb) == yb).mean() for Xa, ya, Xb, yb in ctx['folds']])
        if s > best+1e-12: best, bC = s, C
    m = _l1(bC).fit(ctx['Xp'], ctx['y'])
    S = np.where(np.abs(m.coef_[0]) > 1e-8)[0]
    return S if len(S) else np.array([int(np.argmax(np.abs(m.coef_[0])))])
def sel_rf(ctx, mult=1.0):
    rf = RandomForestClassifier(100, random_state=ctx['seed'], n_jobs=1).fit(ctx['Xp'], ctx['y'])
    imp = rf.feature_importances_; S = np.where(imp > mult*imp.mean())[0]
    return S if len(S) else np.array([int(np.argmax(imp))])
def sel_sfs(ctx):
    sc = wrapper_scorer(ctx['folds'], lambda: SVC(kernel='rbf', C=1.0)); S = []; best = -1
    while True:
        cand = [j for j in range(ctx['d']) if j not in S]
        if not cand: break
        v = [sc(S+[j]) for j in cand]; k = int(np.argmax(v))
        if v[k] > best+1e-12: S.append(cand[k]); best = v[k]
        else: break
    return np.array(sorted(S))
def sel_pso(ctx, P=12, T=15, lam=0.01):
    d = ctx['d']; rng = np.random.default_rng(ctx['seed']+7)
    sc = wrapper_scorer(ctx['folds'], lambda: KNeighborsClassifier(5))
    def fit(x):
        S = np.where(x)[0]
        return -1e9 if len(S) == 0 else sc(list(S))-lam*len(S)/d
    x = rng.random((P, d)) < 0.5
    for i in range(P):
        if not x[i].any(): x[i, rng.integers(d)] = True
    v = rng.uniform(-1, 1, (P, d)); pb = x.copy(); pf = np.array([fit(xi) for xi in x])
    g = pb[np.argmax(pf)].copy(); gf = pf.max()
    for t in range(T):
        for i in range(P):
            v[i] = 0.7*v[i]+1.5*rng.random(d)*(pb[i].astype(float)-x[i])+1.5*rng.random(d)*(g.astype(float)-x[i])
            v[i] = np.clip(v[i], -4, 4)
            x[i] = rng.random(d) < 1/(1+np.exp(-v[i]))
            if not x[i].any(): x[i, rng.integers(d)] = True
            f = fit(x[i])
            if f > pf[i]: pf[i] = f; pb[i] = x[i].copy()
            if f > gf: gf = f; g = x[i].copy()
    return np.where(g)[0]
SELECTORS = {'NoFS': sel_none, 'IG': sel_ig, 'mRMR': sel_mrmr, 'L1': sel_l1, 'RF': sel_rf, 'SFS-SVM': sel_sfs, 'bPSO-kNN': sel_pso}

# ---------------------------------------------------------------- classifiers
CLFS = ['NB', 'kNN', 'SVM', 'LR', 'RF']
def make_clf(name, seed, cw=False, hp=None):
    hp = hp or {}
    if name == 'NB': return GaussianNB(**hp)
    if name == 'kNN': return KNeighborsClassifier(**({'n_neighbors': 5} | hp))
    if name == 'SVM': return SVC(kernel='rbf', C=hp.get('C', 1.0), class_weight='balanced' if cw else None)
    if name == 'LR': return LogisticRegression(C=hp.get('C', 1.0), max_iter=2000, class_weight='balanced' if cw else None)
    if name == 'RF': return RandomForestClassifier(100, random_state=seed, n_jobs=1, class_weight='balanced' if cw else None, **hp)
GRID = {'NB': [{'var_smoothing': v} for v in (1e-9, 1e-7, 1e-5)], 'kNN': [{'n_neighbors': k} for k in (3, 5, 9)],
        'SVM': [{'C': c} for c in (0.1, 1, 10)], 'LR': [{'C': c} for c in (0.1, 1, 10)], 'RF': [{'min_samples_leaf': m} for m in (1, 3)]}
def fit_clf(name, Xa, ya, seed, cw=False, hp=None):
    c = make_clf(name, seed, cw, hp)
    if cw and name == 'NB':
        w = np.where(ya == 1, 0.5/max((ya == 1).mean(), 1e-9), 0.5/max((ya == 0).mean(), 1e-9)); c.fit(Xa, ya, sample_weight=w)
    else: c.fit(Xa, ya)
    return c
def score_of(c, X):
    return c.decision_function(X) if hasattr(c, 'decision_function') else c.predict_proba(X)[:, 1]
def tune(name, Xa, ya, seed, imb, catS):
    best, bh = -1, GRID[name][0]
    for hp in GRID[name]:
        s = []
        for a, b in StratifiedKFold(3, shuffle=True, random_state=seed+99).split(Xa, ya):
            Xi, yi = Xa[a], ya[a]
            if imb in ('smote', 'smotenc'): Xi, yi = smote(Xi, yi, np.random.default_rng(seed), 5, catS if imb == 'smotenc' else None)
            c = fit_clf(name, Xi, yi, seed, imb == 'cw', hp); s.append(bacc(ya[b], c.predict(Xa[b])))
        if np.mean(s) > best+1e-12: best, bh = np.mean(s), hp
    return bh

# ---------------------------------------------------------------- one arm on one dataset
DEFAULT_SELS = [(k, k, {}) for k in SELECTORS]
SENS_SELS = [('IG_0.02', 'IG', {'thr': 0.02}), ('IG_0.10', 'IG', {'thr': 0.10}), ('mRMR_0.3', 'mRMR', {'frac': 0.3}),
             ('mRMR_0.7', 'mRMR', {'frac': 0.7}), ('RF_0.5x', 'RF', {'mult': 0.5}), ('RF_1.5x', 'RF', {'mult': 1.5}),
             ('bPSO_20x30', 'bPSO-kNN', {'P': 20, 'T': 30}), ('bPSO_lam0', 'bPSO-kNN', {'lam': 0.0}), ('bPSO_lam0.05', 'bPSO-kNN', {'lam': 0.05})]
ARMS = {
 'base':      dict(refit=False, imb='smote', leak=(), nested=False, sels=DEFAULT_SELS),
 'final':     dict(refit=True,  imb='smote', leak=(), nested=False, sels=DEFAULT_SELS, keep=True),
 'leak_prep': dict(refit=False, imb='smote', leak=('prep',), nested=False, sels=DEFAULT_SELS),
 'leak_sel':  dict(refit=False, imb='smote', leak=('sel',), nested=False, sels=DEFAULT_SELS),
 'leak_smote':dict(refit=False, imb='smote', leak=('smote',), nested=False, sels=DEFAULT_SELS),
 'leak_all':  dict(refit=False, imb='smote', leak=('prep', 'sel', 'smote'), nested=False, sels=DEFAULT_SELS),
 'nosmote':   dict(refit=True,  imb='none',  leak=(), nested=False, sels=DEFAULT_SELS),
 'classw':    dict(refit=True,  imb='cw',    leak=(), nested=False, sels=DEFAULT_SELS),
 'smotenc':   dict(refit=True,  imb='smotenc', leak=(), nested=False, sels=DEFAULT_SELS),
 'sens':      dict(refit=True,  imb='smote', leak=(), nested=False, sels=SENS_SELS),
 'nested':    dict(refit=True,  imb='smote', leak=(), nested=True,  sels=DEFAULT_SELS),
}
def run_arm(dname, arm, data, max_folds=None, outdir='chunks'):
    A = ARMS[arm]; X, y, catcols = data[dname]
    Xr = X.values.astype(float); y = np.asarray(y); d = Xr.shape[1]
    cat = np.array([c in catcols for c in X.columns])
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(Xr, y))
    if max_folds: cv = cv[:max_folds]
    leak = A['leak']; rows = []; preds = {}
    Xg = None
    if 'prep' in leak or 'smote' in leak:
        Xg = prep_apply(Xr, prep_fit(Xr)); yg = y
    if 'smote' in leak:
        Xg, yg = smote(Xg, yg, np.random.default_rng(42), 5, None)   # oversample the whole dataset before splitting
        cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(Xg, yg))
        if max_folds: cv = cv[:max_folds]
    glob_sub = {}
    if 'sel' in leak:   # selection on all data once
        Xs = Xg if Xg is not None else prep_apply(Xr, prep_fit(Xr)); ys = yg if Xg is not None else y
        base = Xr if Xg is None else Xg
        ctx = dict(Xp=Xs, y=ys, d=d, seed=42, folds=inner_folds(base, Xs, ys, 42, False))
        for lab, nm, kw in A['sels']: glob_sub[lab] = SELECTORS[nm](ctx, **kw) if nm != 'NoFS' else sel_none(ctx)
    for fi, (tr, te) in enumerate(cv):
        seed = 42+fi
        if Xg is not None:
            Xtr_p, Xte_p = Xg[tr], Xg[te]; ytr = yg[tr]; yte = yg[te]; Xtr_raw = Xg[tr]
        else:
            ytr, yte = y[tr], y[te]; Xtr_raw = Xr[tr]
            pp = prep_fit(Xtr_raw); Xtr_p = prep_apply(Xtr_raw, pp); Xte_p = prep_apply(Xr[te], pp)
        maj = np.bincount(ytr).argmax(); maj_acc = float((yte == maj).mean())
        refit = A['refit'] and Xg is None
        ctx = None
        if 'sel' not in leak:
            ctx = dict(Xp=Xtr_p, y=ytr, d=d, seed=seed, folds=inner_folds(Xtr_raw, Xtr_p, ytr, seed+500, refit))
        for lab, nm, kw in A['sels']:
            t0 = time.perf_counter()
            S = glob_sub[lab] if 'sel' in leak else SELECTORS[nm](ctx, **kw)
            tsel = time.perf_counter()-t0
            S = np.asarray(S, dtype=int); Xa = Xtr_p[:, S]; Xb = Xte_p[:, S]; ya = ytr
            imb = A['imb']; catS = cat[S]
            if Xg is None or 'smote' not in leak:
                if imb in ('smote', 'smotenc'):
                    Xa, ya = smote(Xa, ya, np.random.default_rng(seed), 5, catS if imb == 'smotenc' else None)
            bits = ''.join('1' if j in set(S.tolist()) else '0' for j in range(d))
            for cn in CLFS:
                hp = tune(cn, Xtr_p[:, S], ytr, seed, imb, catS) if A['nested'] else None
                t1 = time.perf_counter(); c = fit_clf(cn, Xa, ya, seed, imb == 'cw', hp); tfit = time.perf_counter()-t1
                t2 = time.perf_counter(); p = c.predict(Xb); sc = score_of(c, Xb); tpred = time.perf_counter()-t2
                tp = int(((p == 1) & (yte == 1)).sum()); tn = int(((p == 0) & (yte == 0)).sum())
                fp = int(((p == 1) & (yte == 0)).sum()); fn = int(((p == 0) & (yte == 1)).sum())
                rec = tp/max(tp+fn, 1); spec = tn/max(tn+fp, 1); prec = tp/max(tp+fp, 1)
                f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0.0
                try: auc = roc_auc_score(yte, sc); pr = average_precision_score(yte, sc)
                except Exception: auc = pr = np.nan
                rows.append(dict(dataset=dname, arm=arm, fold=fi, selector=lab, clf=cn, n_sel=len(S), subset=bits,
                    acc=(p == yte).mean(), bacc=(rec+spec)/2, f1=f1, recall=rec, spec=spec, auc=auc, prauc=pr,
                    maj_acc=maj_acc, t_sel=tsel, t_fit=tfit, t_pred=tpred, n_train=len(ya), n_test=len(yte), hp=str(hp)))
                if A.get('keep'): preds['%d|%s|%s' % (fi, lab, cn)] = np.stack([yte, p, sc.astype(float)])
    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    tag = ('%s__%s' % (arm, dname)).replace(' ', '_').replace('.', '')
    df.to_csv('%s/%s.csv' % (outdir, tag), index=False)
    if preds: np.savez_compressed('%s/%s_preds.npz' % (outdir, tag), **preds)
    return df
