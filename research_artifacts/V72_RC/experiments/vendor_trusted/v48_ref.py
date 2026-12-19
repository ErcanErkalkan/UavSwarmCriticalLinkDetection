import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd,zipfile,json,hashlib
from multiprocessing import Pool
from run_kinematic import c,graph,thresholds,direct
from run_factorial import ar,lib
ROOT=Path(__file__).resolve().parent.parent
H=.05; T=201; N=50; REPS=8; RHOS=[0.,.9]

def norm(x):return np.linalg.norm(x,axis=-1)
def stats(x):return float(np.mean(x)),float(np.max(x))
def legacy(cfg, panel):
 rng=c.make_rng(cfg.seed);s=c.SwarmState.random_init(cfg,rng)
 if panel=='V':s.acc_cmd.fill(0);s.jerk.fill(0)
 states=[]
 for t in range(T):
  states.append(s.copy())
  if t==T-1:break
  if panel=='K':s.step_random_kinematics(cfg,rng)
  else:s.vel=c._clip_rows_norm(.98*s.vel+np.sqrt(1-.98**2)*rng.normal(0,cfg.v_max/4,s.vel.shape),cfg.v_max);s.pos=s.pos+H*s.vel
 return states

def smooth(cfg,s0):
 rng=np.random.default_rng(np.random.SeedSequence([480048,cfg.seed]));target=c._clip_rows_norm(rng.normal(0,cfg.v_max/4,s0.vel.shape),cfg.v_max);m=(s0.vel+target)/2;d=(s0.vel-target)/2;dn=norm(d);om=np.minimum(1.2,np.minimum(6/np.maximum(dn,1e-12),np.sqrt(12/np.maximum(dn,1e-12))))[:,None]
 def at(t):
  s=s0.copy();s.pos=s0.pos+m*t+d*np.sin(om*t)/om;s.vel=m+d*np.cos(om*t);s.acc_cmd=-om*d*np.sin(om*t);s.jerk=-om**2*d*np.cos(om*t);return s
 states=[at(t*H) for t in range(T)]
 assert np.max(norm(np.array([s.vel for s in states])))<=23+1e-10
 assert np.max(norm(np.array([s.acc_cmd for s in states])))<=6+1e-10
 assert np.max(norm(np.array([s.jerk for s in states])))<=12+1e-10
 # Independent numerical integration of v and a, Simpson over each small interval.
 pv=[];av=[];jv=[]
 for t in range(T-1):
  a,b=states[t:t+2];mid=at((t+.5)*H)
  pv.append(norm(b.pos-a.pos-H*(a.vel+4*mid.vel+b.vel)/6));av.append(norm(b.vel-a.vel-H*(a.acc_cmd+4*mid.acc_cmd+b.acc_cmd)/6));jv.append(norm(b.acc_cmd-a.acc_cmd-H*(a.jerk+4*mid.jerk+b.jerk)/6))
 mx=[float(np.max(x)) for x in (pv,av,jv)];assert max(mx)<1e-6,mx
 return states,dict(simpson_pos_max=mx[0],simpson_vel_max=mx[1],simpson_acc_max=mx[2],omega_max=float(om.max()))

def diagnostic(states,mode,panel,seed,density):
 p,v,a,j=[np.array([getattr(s,n) for s in states]) for n in ['pos','vel','acc_cmd','jerk']];af=np.diff(v,axis=0)/H;jf=np.diff(af,axis=0)/H
 ea=norm(a[2:]-af[1:]);ej=norm(j[2:]-jf);an=norm(af[1:]);jn=norm(jf);vnorm=norm(v[2:]);
 f=dict(panel=panel,seed=seed,density=density,mode=mode,node_samples=an.size,acc_mismatch_mean=float(ea.mean()),acc_mismatch_max=float(ea.max()),jerk_mismatch_mean=float(ej.mean()),jerk_mismatch_max=float(ej.max()),fd_acc_mean=float(an.mean()),fd_acc_max=float(an.max()),fd_jerk_mean=float(jn.mean()),fd_jerk_max=float(jn.max()),fd_acc_above60=int((an>60+1e-8).sum()),fd_jerk_above100=int((jn>100+1e-8).sum()),stored_acc_max=float(norm(a[2:]).max()),stored_jerk_max=float(norm(j[2:]).max()),speed_max=float(vnorm.max()),speed_at_cap=int((vnorm>=23-1e-8).sum()))
 for name,pred in [('CV',p[2:-1]+H*v[2:-1]),('CA',p[2:-1]+H*v[2:-1]+.5*H**2*a[2:-1]),('CAJ',p[2:-1]+H*v[2:-1]+.5*H**2*a[2:-1]+H**3*j[2:-1]/6)]:
  e=norm(p[3:]-pred);f[name+'_sq_sum']=float(np.sum(e**2));f[name+'_n']=e.size;f[name+'_rmse']=float(np.sqrt(np.mean(e**2)))
 return f

def evaluate(cfg,states,mode,panel,seed,density):
 m=c.ACLDCore(cfg);p=np.array([s.pos for s in states]);v=np.array([s.vel for s in states]);outs=[];ins=[];split=[]
 for s in states:
  o,i=thresholds(m,s);outs.append(o);ins.append(i);split.append(graph(np.vstack([s.pos,np.zeros((1,3))]),o,i)[0])
 sp=np.array(split);steps=np.flatnonzero(sp[2:-1]==0)+2;y=sp[steps+1];o=np.ascontiguousarray(np.array(outs)[steps]);i=np.ascontiguousarray(np.array(ins)[steps]);pred=p+H*v;checks=0
 for jj in ([0,len(steps)//2,len(steps)-1] if len(steps) else []):
  t=steps[jj];assert graph(np.vstack([pred[t],np.zeros((1,3))]),o[jj],i[jj])==direct(m,states[t]);checks+=1
 rows=[]
 if len(steps):
  for rep in range(1,REPS+1):
   g=np.random.default_rng(np.random.SeedSequence([430043,seed,rep]));zi=g.normal(size=(200,50,3));forecast=np.zeros((len(RHOS),len(steps),51,3))
   for k,rho in enumerate(RHOS):forecast[k,:,:50]=pred[steps]+2*ar(zi,rho)[steps]
   ans=np.zeros((len(RHOS),len(steps),3),np.int32);lib.replay_batch(forecast.ctypes.data,o.ctypes.data,i.ctypes.data,ans.ctypes.data,len(RHOS),len(steps));assert np.all(ans[:,:,0]<=ans[:,:,1]) and np.all(ans[:,:,1]<=ans[:,:,2])
   for k,rho in enumerate(RHOS):rows.append(pd.DataFrame(dict(panel=panel,seed=seed,density=density,mode=mode,step=steps,rep=rep,rho=rho,y=y,C=ans[k,:,0],A=ans[k,:,1],T=ans[k,:,2])))
 df=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['panel','seed','density','mode','step','rep','rho','y','C','A','T'])
 truth=pd.DataFrame(dict(panel=panel,seed=seed,density=density,mode=mode,step=np.arange(2,200),disconnected=sp[2:-1],next_disconnected=sp[3:]))
 return df,truth,checks

def job(spec):
 panel,seed,density=spec;cfg=c.ACLDConfig(n_uavs=50,include_ground_station=True,density_scale_mode=density,jnr_db=None,alpha=0.,beta=.10,gamma=.20,delta=.10,zeta=.05,risk_band_fraction=.97,seed=seed)
 states=legacy(cfg,panel);mode='K_CMD' if panel=='K' else 'V_ZERO';fd=[s.copy() for s in states];v=np.array([s.vel for s in states]);af=np.diff(v,axis=0)/H;jf=np.diff(af,axis=0)/H
 for t in range(2,T):fd[t].acc_cmd=af[t-1].copy();fd[t].jerk=jf[t-2].copy()
 ds=[(mode,states,{}),(panel+'_FD',fd,{})]
 if panel=='K':
  ss,diag=smooth(cfg,states[0]);ds.append(('S',ss,diag))
 allr=[];allt=[];allq=[];checks=0;arch=0
 for mode,st,extra in ds:
  r,t,cnt=evaluate(cfg,st,mode,panel,seed,density);checks+=cnt;allr.append(r);allt.append(t);allq.append({**diagnostic(st,mode,panel,seed,density),**extra})
  if mode in ['K_CMD','V_ZERO']:
   with zipfile.ZipFile(ROOT/'V43_reference.zip') as z:
    with z.open(f'outputs/{panel}_{seed}_{density}.csv.gz') as f: ref=pd.read_csv(f,compression='gzip')
   ref=ref[(ref.step>=2)&(ref.rho.isin(RHOS))];keys=['step','rep','rho'];cols=keys+['y','C','A','T'];a=r[cols].sort_values(keys).reset_index(drop=True);b=ref[cols].sort_values(keys).reset_index(drop=True);assert np.array_equal(a.to_numpy(),b.to_numpy()),(spec,a.shape,b.shape);arch+=len(a)
 base=f'{panel}_{seed}_{density}';pd.concat(allr,ignore_index=True).to_csv(ROOT/'outputs'/f'{base}_decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0});pd.concat(allt,ignore_index=True).to_csv(ROOT/'outputs'/f'{base}_truth.csv',index=False);pd.DataFrame(allq).to_csv(ROOT/'outputs'/f'{base}_kinematics.csv',index=False);return dict(panel=panel,seed=seed,density=density,graph_checks=checks,archive_rows=arch,decisions=sum(map(len,allr)))
if __name__=='__main__':
 (ROOT/'outputs').mkdir(exist_ok=True);jobs=[(p,s,d) for p,b in [('K',930000),('V',940000)] for s in range(b+1,b+5) for d in ['medium','dense']]
 with Pool(4) as pool:
  rows=[]
  for r in pool.imap(job,jobs):print(r,flush=True);rows.append(r)
 pd.DataFrame(rows).to_csv(ROOT/'run_checks.csv',index=False)
