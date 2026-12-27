
import os, sys, json, subprocess
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_lib as A
os.makedirs('tables', exist_ok=True)
O, S, C = A.ORDER, A.SELS, A.CLFS
out = {}
fin = A.load('final', O); fl = A.fold_level(fin)
base = A.load('base', O); fb = A.fold_level(base)

def msd(fl_, metric='acc', scale=100):
    g = fl_.groupby(['dataset','selector'])[metric]; m = (g.mean()*scale).unstack().loc[O, S]; s = (g.std()*scale).unstack().loc[O, S]
    return m, s
# ---- Tables 2-4 analogues (final arm)
m, s = msd(fl); t2 = m.round(1).astype(str)+' ± '+s.round(1).astype(str); t2.to_csv('tables/T2_accuracy_final.csv'); m.round(2).to_csv('tables/T2_accuracy_final_mean.csv')
m3, s3 = msd(fl, 'n_sel', 1); (m3.round(1).astype(str)+' ± '+s3.round(1).astype(str)).to_csv('tables/T3_n_features_final.csv')
st = A.stability(fin); st.to_csv('tables/T4_stability_final_long.csv', index=False)
stj = st.pivot(index='dataset', columns='selector', values='jaccard').loc[O, S]; stj.loc['Mean'] = stj.mean(); stj.round(2).to_csv('tables/T4_jaccard_final.csv')
stk = st.pivot(index='dataset', columns='selector', values='kuncheva_adj').loc[O, S]; stk.loc['Mean'] = stk.mean(); stk.round(2).to_csv('tables/T4b_kuncheva_adj_final.csv')
# ---- Table 5: by classifier
t5 = fin.groupby(['clf','dataset','selector','fold']).acc.mean().reset_index().groupby(['clf','selector']).acc.mean().unstack().loc[C, S]*100
t5.round(1).to_csv('tables/T5_acc_by_classifier_final.csv')
# ---- Table 6: corrected tests + Holm/BH + CI + TOST
r = A.nb_tests(fl, 'acc', margin=1.0); r.to_csv('tables/T6_nb_tests_final.csv', index=False)
r2 = A.nb_tests(fl, 'acc', margin=2.0); r2[['dataset','selector','tost_p']].rename(columns={'tost_p':'tost_p_margin2'}).to_csv('tables/T6b_tost_margin2.csv', index=False)
no_sh = r[r.dataset != 'Statlog Heart'].copy(); no_sh['p_holm'] = A.holm(no_sh.p); no_sh['p_bh'] = A.bh(no_sh.p)
no_sh.to_csv('tables/T6c_nb_tests_without_statlog.csv', index=False)
out['n_p05'] = int((r.p < .05).sum()); out['n_holm05'] = int((r.p_holm < .05).sum()); out['n_bh05'] = int((r.p_bh < .05).sum())
out['n_equiv_1pt'] = int(r.equiv.sum()); out['n_equiv_2pt'] = int((r2.tost_p < .05).sum()); out['n_tests'] = int(len(r))
# ---- Table 7 and cross-dataset tests
met = {k: fl.groupby(['dataset','selector'])[k].mean().unstack().loc[O, S]*100 for k in ['acc','bacc','f1','recall','spec','auc','prauc']}
t7 = pd.DataFrame({k: v.mean() for k, v in met.items()}).T; t7.loc['n_features_share'] = (fl.groupby(['dataset','selector']).n_sel.mean().unstack().loc[O, S].div(fl.groupby(['dataset','selector']).n_sel.mean().unstack().loc[O, 'NoFS'], axis=0)).mean()
t7.loc['jaccard'] = stj.loc['Mean']; t7.loc['rank_bacc'] = met['bacc'].rank(axis=1, ascending=False).mean(); t7.round(2).to_csv('tables/T7_cross_dataset_final.csv')
for k, v in met.items(): v.round(2).to_csv('tables/M_%s_per_dataset_final.csv' % k)
def cross(accm, label):
    res = {}
    fr = stats.friedmanchisquare(*[accm[s_].values for s_ in S]); res['friedman_chi2'] = float(fr.statistic); res['friedman_p'] = float(fr.pvalue); res['n_datasets'] = len(accm)
    pairs = [('SFS-SVM','NoFS'), ('SFS-SVM','IG'), ('IG','NoFS'), ('bPSO-kNN','NoFS'), ('L1','NoFS'), ('mRMR','NoFS'), ('RF','NoFS')]
    ps = []
    for a, b in pairs:
        d = accm[a]-accm[b]; w = stats.wilcoxon(d, method='exact'); ps.append(w.pvalue); res['W_%s_vs_%s' % (a, b)] = dict(mean_diff=float(d.mean()), W=float(w.statistic), p=float(w.pvalue))
    adj = A.holm(ps)
    for (a, b), p_ in zip(pairs, adj): res['W_%s_vs_%s' % (a, b)]['p_holm_7'] = float(p_)
    adj3 = A.holm(ps[:3])
    for (a, b), p_ in zip(pairs[:3], adj3): res['W_%s_vs_%s' % (a, b)]['p_holm_3'] = float(p_)
    out[label] = res
cross(met['acc'], 'cross_all7'); cross(met['bacc'], 'cross_all7_bacc')
cross(met['acc'].drop(index='Statlog Heart'), 'cross_without_statlog'); cross(met['bacc'].drop(index='Statlog Heart'), 'cross_without_statlog_bacc')
# ---- baseline comparison with majority class
maj = fin[fin.clf == 'NB'].groupby(['dataset','fold']).maj_acc.first().groupby('dataset').mean().loc[O]*100
nofs = met['acc'].NoFS; nb = met['bacc'].NoFS
pd.DataFrame({'majority_acc': maj, 'NoFS_acc': nofs, 'NoFS_bacc': nb, 'majority_bacc': 50.0, 'prevalence_pos': [np.nan]*7}).round(1).to_csv('tables/R2_4_majority_baseline.csv')
# ---- timing
tm = fin.groupby('selector')[['t_sel','t_fit','t_pred']].mean(); tm['t_sel_per_fold_s'] = fin[fin.clf == 'NB'].groupby('selector').t_sel.mean(); tm.to_csv('tables/R2_7_timing_by_selector.csv')
fin[fin.clf == 'NB'].groupby(['dataset','selector']).t_sel.mean().unstack().loc[O, S].round(3).to_csv('tables/R2_7_selection_time_by_dataset.csv')
fin.groupby(['clf'])[['t_fit','t_pred']].mean().to_csv('tables/R2_7_timing_by_classifier.csv')
# ---- WDBC IG check
w = fin[(fin.dataset == 'WDBC') & (fin.selector == 'IG') & (fin.clf == 'NB')].sort_values('fold')
out['wdbc_ig'] = dict(mean_n=float(w.n_sel.mean()), min_n=int(w.n_sel.min()), max_n=int(w.n_sel.max()), jaccard=float(st[(st.dataset == 'WDBC') & (st.selector == 'IG')].jaccard.iloc[0]))
# ---- feature selection frequency
import leakage_benchmark as L
D = L.load_all(); rows = []
for d in O:
    names = list(D[d][0].columns)
    for s_ in S:
        g = fin[(fin.dataset == d) & (fin.selector == s_) & (fin.clf == 'NB')]
        B = np.array([[c == '1' for c in b] for b in g.subset]); f = B.mean(0)
        for n_, v in zip(names, f): rows.append(dict(dataset=d, selector=s_, feature=n_, freq=v))
pd.DataFrame(rows).to_csv('tables/R2_8_selection_frequency.csv', index=False)
# ---- hardware
try: hw = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
except Exception: hw = ''
out['hardware'] = {l.split(':')[0].strip(): l.split(':', 1)[1].strip() for l in hw.splitlines() if ':' in l and l.split(':')[0].strip() in ('Model name', 'CPU(s)', 'Architecture')}
import sklearn, scipy; out['versions'] = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
# ---- arm comparisons
def armtab(arm, ds=O):
    d_ = A.fold_level(A.load(arm, ds)); return d_
arms = {}
for a in ['base','final','leak_prep','leak_sel','leak_smote','leak_all','nosmote','classw','smotenc','nested']:
    try:
        d_ = armtab(a); arms[a] = d_
    except Exception as e: print('arm missing', a, e)
rows = []
for a, d_ in arms.items():
    for k in ['acc','bacc','f1','recall','spec']:
        mm = d_.groupby(['dataset','selector'])[k].mean().unstack().reindex(columns=S).loc[[x for x in O if x in d_.dataset.unique()]]
        for s_ in S: rows.append(dict(arm=a, metric=k, selector=s_, mean_over_datasets=mm[s_].mean()*100, n_datasets=len(mm)))
pd.DataFrame(rows).to_csv('tables/ARMS_summary_mean_over_datasets.csv', index=False)
rows = []
for a, d_ in arms.items():
    for k in ['acc','bacc']:
        mm = (d_.groupby(['dataset','selector'])[k].mean()*100).reset_index(); mm['arm'] = a; mm['metric'] = k; rows.append(mm)
pd.concat(rows).to_csv('tables/ARMS_per_dataset.csv', index=False)
# vertebral without degree_spondylolisthesis
try:
    vn = A.fold_level(pd.concat([pd.read_csv('chunks/final__Vertebral_noDS.csv', dtype={'subset': str})])); vv = fl[fl.dataset == 'Vertebral Col.']
    tv = pd.DataFrame({'with_DS_acc': vv.groupby('selector').acc.mean()*100, 'without_DS_acc': vn.groupby('selector').acc.mean()*100, 'with_DS_bacc': vv.groupby('selector').bacc.mean()*100, 'without_DS_bacc': vn.groupby('selector').bacc.mean()*100, 'with_DS_nsel': vv.groupby('selector').n_sel.mean(), 'without_DS_nsel': vn.groupby('selector').n_sel.mean()}).loc[S]
    tv.round(2).to_csv('tables/R2_3_vertebral_without_DS.csv'); out['vertebral'] = tv.round(2).to_dict()
except Exception as e: print('vertebral noDS missing', e)
# sensitivity
try:
    sens = A.load('sens', O); sf = A.fold_level(sens); sm = sf.groupby(['dataset','selector'])[['acc','bacc','n_sel']].mean().reset_index()
    sm.to_csv('tables/R1_5_6_sensitivity_per_dataset.csv', index=False); sm.groupby('selector')[['acc','bacc','n_sel']].mean().round(3).to_csv('tables/R1_5_6_sensitivity_summary.csv')
except Exception as e: print('sens missing', e)
json.dump(out, open('tables/summary.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)[:6000])
