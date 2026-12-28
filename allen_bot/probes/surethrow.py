import json, sys, numpy as np
from collections import defaultdict, Counter
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict, load_game_constants
C=json.dumps(load_game_constants()); z=np.zeros((6,5),np.float32); seed=int(sys.argv[1]); rng=np.random.default_rng(seed); T=4
def rot(u,k,n): t=2*np.pi*k/n; return np.array([u[0]*np.cos(t)-u[1]*np.sin(t),u[1]*np.cos(t)+u[0]*np.sin(t)])
SAVE=[('slash',0)]+[('dash',k) for k in (2,6,0,4,1,3,5,7)]+[('walk',k) for k in (2,6,4,1,7,3,5,0)]
WAYS={'throw, tap':2,'throw, half charge':20,'throw, full charge':42,'dash in + slash':-1,'slash':-2}
def go(sim,me,u,gap,way,opt,react,cd):
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him=me+u*gap; f=float(np.arctan2(u[1],u[0])); ch=WAYS[way]; rel=T+max(ch,0)
    sim.set_player_state(0,dict(x=float(me[0]),y=float(me[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=1,facing=f)); sim.set_player_state(1,dict(x=float(him[0]),y=float(him[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=0,facing=f+np.pi))
    kind,k=opt; t0=rel+react
    if cd: sim.set_player_state(1,dict(dash_cd=2.5))
    for t in range(rel+70):
        a=z.copy()
        if ch>0:
            if t<=rel: a[0,:2]=u
            if T<=t<rel: a[0,2]=1
        elif ch==-1:
            a[0,:2]=u
            if T<=t<T+2: a[0,3]=1
            p,q=S[0]
            if t>T+2 and np.hypot(p['x']-q['x'],p['y']-q['y'])<3.4 and t%2==0: a[0,4]=1
        else:
            if t in(T-1,T): a[0,:2]=u
            if T<=t<T+2: a[0,4]=1
        if t>=t0-1 and kind!='stand':
            d=rot(-u,k,8)
            if t>=t0 or kind!='walk': a[1,:2]=d
            if kind=='dash' and t0<=t<t0+2: a[1,3]=1
            if kind=='slash' and t0<=t<t0+2: a[1,4]=1
        sim.step(a); s=sim.get_snapshot(); S[0]=p,q=s['players'][:2]
        if not q['alive']: return 1,(t-rel+1)/60
        if not p['alive']: return -1,0
    return 0,0
S=[None]; gaps=[2,3,4,5,6,8,10,12]; reacts=(0,3,6,9,12,18); land=defaultdict(list); tm=defaultdict(list); sure=defaultdict(list); why=defaultdict(Counter)
for m in (('rooms','square'),('enclosed','maze'),('temple','pinball'))[seed%3]:
    sim=SimCore(C,json.dumps(load_arena_dict(m)),0,2,False,False,obs_version=2); sim.reset(1); c=np.array([[p['x'],p['y']] for p in sim.get_snapshot()['players'][:2]]).mean(0); got=0
    for k in range(200):
        if got>=int(sys.argv[2]): break
        me=c+rng.uniform(-9,9,2); u=rot(np.array([1.,0.]),rng.uniform(0,16),16); S[0]=sim.get_snapshot()['players'][:2]
        if go(sim,me,u,7.,'throw, tap',('stand',0),0,0)[0]!=1: continue
        got+=1
        for w in WAYS:
            for g in gaps:
                if w=='slash' and g>5: continue
                r,t=go(sim,me,u,g,w,('stand',0),0,0); land[w,g].append(r==1)
                if r!=1: continue
                tm[w,g].append(t)
                for cd in (0,1):
                    alive=True
                    for react in reversed(reacts):  # what works late works early, too: stop at the first that nobody survives from the late end
                        ok=True
                        for o in SAVE:
                            if cd and o[0]=='dash': continue
                            if go(sim,me,u,g,w,o,react,cd)[0]!=1: ok=False; why[w,cd,react][o[0]]+=1; break
                        sure[w,cd,react,g].append(ok)
import pickle; pickle.dump((dict(land),dict(tm),dict(sure),dict(why)),open(f'/tmp/st_{seed}.pkl','wb'))
