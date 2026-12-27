
import os, sys, time, glob
os.environ["OMP_NUM_THREADS"]="1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing as mp
import leakage_benchmark as L
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chunks')
DS = ['HCC','WDBC','ILPD','Cleveland','Statlog Heart','Vertebral Col.','Hepatitis']
def tag(arm, d): return ('%s__%s' % (arm, d)).replace(' ', '_').replace('.', '')
def job(a):
    arm, d = a
    if os.path.exists('%s/%s.csv' % (OUT, tag(arm, d))): return (arm, d, 0.0, 'skip')
    t = time.time(); D = L.load_all(); L.run_arm(d, arm, D, outdir=OUT)
    return (arm, d, time.time()-t, 'ok')
if __name__ == '__main__':
    arms = sys.argv[1].split(',')
    jobs = [(a, d) for a in arms for d in DS]
    if 'final' in arms: jobs.append(('final', 'Vertebral noDS'))
    if 'base' in arms: jobs.append(('base', 'Vertebral noDS'))
    with mp.Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            print(time.strftime('%H:%M:%S'), r, flush=True)
    print('ALL DONE', flush=True)
