import json, sys, numpy as np
from collections import defaultdict
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict, load_game_constants
C=json.dumps(load_game_constants()); z=np.zeros((6,5),np.float32); rng=np.random.default_rng(int(sys.argv[1])); T=12
def rot(u,k,n): t=2*np.pi*k/n; return np.array([u[0]*np.cos(t)-u[1]*np.sin(t),u[1]*np.cos(t)+u[0]*np.sin(t)])
LAST=[0]
OPT=[('stand',0)]+[('walk',k) for k in range(16)]+[('dash',k) for k in range(8)]+[('slash',0)]+[('dash+slash',0),('back+slash',0)]
def go(sim,me,u,gap,opt,react,cd,armed=1,hisarmed=0,mydash=False,idle=False):
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him=me+u*gap; f=float(np.arctan2(u[1],u[0]))
    sim.set_player_state(0,dict(x=float(me[0]),y=float(me[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=armed,facing=f)); sim.set_player_state(1,dict(x=float(him[0]),y=float(him[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=hisarmed,facing=f+np.pi))
    if cd: sim.set_player_state(1,dict(dash_cd=1.5))
    kind,k=opt; t0=T+react
    for t in range(T+45):
        a=z.copy()
        if mydash:
            if T-1<=t: a[0,:2]=u
            if T<=t<T+2: a[0,3]=1
            if T+4<=t<T+6: a[0,4]=1
        else:
            if t==T-1 or t==T: a[0,:2]=u
            if T<=t<T+2: a[0,4]=1
        if idle: a[0]=0
        if t>=t0-1 and kind!='stand':
            d=rot(-u,k,16 if kind=='walk' else 8) if kind in('walk','dash') else (u if kind=='back+slash' and t>t0+1 else -u)
            if t>=t0 or kind!='walk': a[1,:2]=d
            if kind in('dash','dash+slash') and t0<=t<t0+2: a[1,3]=1
            if kind in('slash','back+slash') and t0<=t<t0+2: a[1,4]=1
            if kind=='dash+slash' and t0+4<=t<t0+6: a[1,4]=1
        sim.step(a); s=sim.get_snapshot(); p,q=s['players'][:2]
        if not q['alive']: return 1
        if not p['alive']: return -1
        LAST[0]=min(LAST[0],t) if False else t
        if armed and p['boomerangs_held']==0: return -2
    return 0
gaps=[1.5,2.5,3.5,3.8,4.1,4.4,4.7,5.0,5.5]; reach=defaultdict(list); tk=defaultdict(list); sure=defaultdict(list); why=defaultdict(lambda:defaultdict(int))
for m in ('rooms','enclosed','temple'):
    sim=SimCore(C,json.dumps(load_arena_dict(m)),0,2,False,False,obs_version=2); sim.reset(1); c=np.array([[p['x'],p['y']] for p in sim.get_snapshot()['players'][:2]]).mean(0); got=0
    for k in range(300):
        if got>=int(sys.argv[2]): break
        me=c+rng.uniform(-7,7,2); u=rot(np.array([1.,0.]),rng.uniform(0,16),16)
        if go(sim,me,u,1.5,('stand',0),0,0)!=1: continue
        got+=1
        for g in gaps:
            r1=go(sim,me,u,g,('stand',0),0,0); tk[g].append((LAST[0]+1-T)/60) if r1==1 else None; reach['my armed slash, he stands',g].append(r1==1); reach['his unarmed slash takes my disc, I stand',g].append(go(sim,me,u,g,('slash',0),0,0,idle=True)==-2)
            if r1!=1: 
                for cd in (0,1):
                    for react in (0,2,3,4,5,6): sure[cd,react,g].append(False)
                continue
            for cd in (0,1):
                for react in (0,2,3,4,5,6):
                    ok=True
                    for o in OPT:
                        if cd and o[0].startswith('dash'): continue
                        v=go(sim,me,u,g,o,react,cd)
                        if v!=1: ok=False; why[cd,react][o[0]]+=1
                    sure[cd,react,g].append(ok)
print('distance               ',' '.join(f'{g:5.1f}' for g in gaps),' spots',len(reach['my armed slash, he stands',1.5]))
for n in ('my armed slash, he stands','his unarmed slash takes my disc, I stand'): print(f'{n:42s}',' '.join(f'{np.mean(reach[n,g]):5.0%}' for g in gaps))
for cd in (0,1):
    for react in (0,2,3,4,5,6):
        tot=sum(why[cd,react].values()) or 1
        print(f"sure kill, his dash {'on cooldown' if cd else 'ready':11s}, he acts {react/60:+.2f} s",' '.join(f'{np.mean(sure[cd,react,g]):5.0%}' for g in gaps),'| what saves him:',', '.join(f'{k} {v/tot:.0%}' for k,v in sorted(why[cd,react].items(),key=lambda x:-x[1])[:4]))

print('time from my button to his death, s            ',' '.join(f'{np.median(tk[g]):5.2f}' if tk[g] else '    -' for g in gaps))