"""D147: every input group: does it vary, does the net use it, is it right, is it the same in training and matches."""
import os,sys,json,numpy as np
from multiprocessing import get_context
import allen_bot.features as X, allen_bot.menu as M
from allen_bot.recall import REC_ME,REC_OPP,REC_DISC
H=os.path.expanduser("~/bfu-field")
OPP={"juker":"juker","mick":"mick","chiraag":f"{H}/chiraag|{H}/chiraag/chiraag_bot/entry.py:Entry","ian":f"{H}/ian|{H}/ian/ian_bot/agent.py:Bot"}
NET="/Users/alljiang/src/bfu-train/runs/xs/ML_s%d/final.pt"
def match(a):
    opp,job,n=a
    import allen_bot.field_eval as F
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import call_round_start
    net,foe=F._make("nets/ML_s1.npz",job,False),F._make(OPP[opp],1,True)
    box=[]; old=net.logits_from_features
    def hook(f): box.append(np.array(f,np.float32).reshape(-1)); return old(f)
    net.logits_from_features=hook
    R,T=[],[]
    for k in range(n):
        kk=job*100+k; arena=F.EVENT_DUEL_MAPS[(kk//2)%6]; seat=kk%2
        e=BoomerangFuEnv(arena_id=arena,active_players=2,powerups_enabled=False,combat_delay_at_start_s=1.2)
        e.reset(seed=52000000+kk,options={"arena_id":arena,"active_players":2,"powerups_enabled":False,"spawn_jitter":1.5,"round_end_delay_s":1.45})
        mi=e.get_map_info(); net.seed=kk
        for b in (net,foe): b.reset(); call_round_start(b,mi)
        me,he=f"player_{seat}",f"player_{1-seat}"
        for t in range(1500):
            if len(e.agents)<2: break
            o=e.get_observations_version(2); ms=e.get_map_state(mi); s=e.get_snapshot()["players"]
            for b in (net,foe):
                if hasattr(b,"observe_map"): b.observe_map(ms)
            nb=len(box); u=net.act(np.array(o[me],np.float32)); v=foe.act(np.array(o[he],np.float32))
            if len(box)>nb:
                R.append(box[-1]); p,q=s[seat],s[1-seat]; T.append([seat,p["dash_cd"],p["slash_cd"],q["dash_cd"],q["slash_cd"],p["alive"] and q["alive"],t])
            box.clear(); e.step({me:u,he:v})
    return opp,np.array(R),np.array(T,float)
def train(a):
    opp,job,steps=a
    import torch; torch.set_num_threads(1)
    from allen_bot.preflight import _duel,_play
    import allen_bot.env as E
    old=E.AllenVecEnv.__init__
    def init(self,*k,**w): w["seat_flip"]=.5; w["round_end_early"]=False; old(self,*k,**w)
    E.AllenVecEnv.__init__=init
    env,p=_duel(NET%1,{"juker":"juker","mick":"mickbot"}.get(opp,"rival:"+opp),32,seed=40+job); R=[]
    def each(t,o,P):
        if t%8==0: R.append(o.numpy()[env.alive[:,0]&env.seat_alive[:,1]].copy())
    _play(env,p,steps,each)
    return opp,np.concatenate(R)
if __name__=="__main__":
    ctx=get_context("spawn")
    with ctx.Pool(5) as P:
        m=P.map_async(match,[(o,j,10) for j in range(3) for o in OPP],chunksize=1); t=P.map_async(train,[(o,j,700) for j in range(2) for o in OPP],chunksize=1)
        m,t=m.get(),t.get()
    np.savez_compressed("out/inp.npz",**{f"m{i}_{o}":r for i,(o,r,_) in enumerate(m)},**{f"T{i}_{o}":q for i,(o,_,q) in enumerate(m)},**{f"t{i}_{o}":r for i,(o,r) in enumerate(t)})
    print("match rows",sum(len(r) for _,r,_ in m),"train rows",sum(len(r) for _,r in t))
