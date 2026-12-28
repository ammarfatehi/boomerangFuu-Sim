import json, numpy as np
from collections import Counter
from bfu_sim._sim_core import SimCore
from training.bridge_obs import load_arena_dict, load_game_constants
C=json.dumps(load_game_constants()); z=np.zeros((6,5),np.float32); rng=np.random.default_rng(1)
def go(sim,me,u,gap,lead,hisdisc,mode,both_dash):
    sim.reset(1)
    for _ in range(80): sim.step(z)
    him=me+u*gap; f=float(np.arctan2(u[1],u[0]))
    sim.set_player_state(0,dict(x=float(me[0]),y=float(me[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=1,facing=f)); sim.set_player_state(1,dict(x=float(him[0]),y=float(him[1]),vx=0.,vy=0.,vs_x=0.,vs_y=0.,boomerangs_held=int(hisdisc),facing=f+np.pi))
    T=16; lost=False
    for t in range(60):
        a=z.copy()
        for i,tt,d in ((0,T,u),(1,T+lead,-u)):
            if i==1 and mode=='stands': continue
            if both_dash:
                if tt-9<=t<=tt+1: a[i,:2]=d
                if tt-8<=t<tt-6: a[i,3]=1
            elif tt-1<=t<=tt+1: a[i,:2]=d
            if tt<=t<tt+2 and (i==0 or mode=='slash'): a[i,4]=1
        sim.step(a); s=sim.get_snapshot(); p,q=s['players'][:2]
        if t>T-14 and p['alive'] and p['boomerangs_held']==0: lost=True
        if not p['alive'] or not q['alive']: return 'both die' if not p['alive'] and not q['alive'] else 'I kill' if p['alive'] else 'he kills'
    return 'I lose my disc' if lost else 'nothing'
R={}; n=0
for m in ('rooms','maze','enclosed','square','temple','pinball'):
    sim=SimCore(C,json.dumps(load_arena_dict(m)),0,2,False,False,obs_version=2); sim.reset(1); c=np.array([[p['x'],p['y']] for p in sim.get_snapshot()['players'][:2]]).mean(0)
    for dash in (0,1):
        got=0
        for k in range(260):
            if got>=14: break
            me=c+rng.uniform(-7,7,2); th=rng.uniform(0,6.283); u=np.array([np.cos(th),np.sin(th)]); gap=rng.uniform(3.5,7.) if dash else rng.uniform(1.2,2.8)
            if go(sim,me,u,gap,0,0,'stands',dash)!='I kill': continue
            got+=1
            for hd in (0,1):
                for lead in (-12,-6,-3,0,3,6,12): R.setdefault((dash,hd,lead),Counter())[go(sim,me,u,gap,lead,hd,'slash',dash)]+=1
for (dash,hd,lead),c in sorted(R.items()):
    n=sum(c.values()); print(f"{'dash+slash' if dash else 'slash     '} he is {'armed  ' if hd else 'UNARMED'} he starts {lead/60:+.2f} s after me (n={n}) | "+'  '.join(f'{k} {c[k]/n:.0%}' for k in ('I kill','he kills','both die','I lose my disc','nothing')))
