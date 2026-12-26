"""Pilot on map seed 100 (never used for results): DQN with full coverage under several settings."""
import sys, numpy as np, torch, time
sys.path.insert(0, '.')
import run
from agents import train
from multiprocessing import Pool
def go(j):
    tag, over, feat, ds = j
    torch.set_num_threads(1)
    env,lo,hi = run.make_env(100)
    data = run.make_data(100, ds)
    X = env.features('fourier')
    if feat=='onehot': X = env.features('onehot')
    if feat=='both': X = np.concatenate([env.features('onehot'), X], 1)
    cfg = dict(run.CFG['train'], **over)
    t=time.time()
    a,v = train('dqn', X, data, cfg, env.gamma, 100)
    return tag, ds, round((env.evaluate(env.one_hot_policy(a))-lo)/(hi-lo),3), round(float(v[env.starts].mean()),2), round(time.time()-t)
jobs=[(tag,o,f,'uniform-sa-20k') for tag,o,f in [('base',{},'f'),('tau.02',{'target_tau':.02},'f'),('steps30k',{'steps':30000},'f'),('h256',{'hidden':256},'f'),('lr3e-4',{'lr':3e-4},'f'),('onehot',{},'onehot'),('both',{},'both'),('both30k',{'steps':30000},'both')]]
with Pool(4) as p:
    for r in p.imap(go,jobs): print(r, flush=True)
