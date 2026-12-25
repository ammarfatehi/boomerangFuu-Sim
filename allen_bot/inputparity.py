"""the same moment through both input pipelines: training env vs match bot"""
import sys,numpy as np
from multiprocessing import get_context
def one(a):
    opp,seed=a
    import os,torch; torch.set_num_threads(1); CK,NP=os.environ.get("CK","/Users/alljiang/src/bfu-train/runs/xs/ML_s1/final.pt"),os.environ.get("NP","nets/ML_s1.npz")
    import allen_bot.env as E
    from allen_bot.preflight import _duel
    from allen_bot.submission_v2 import AllenBotV2
    from training.map_info import call_round_start
    old=E.AllenVecEnv.__init__
    def init(self,*k,**w): w["seat_flip"]=.5; old(self,*k,**w)
    E.AllenVecEnv.__init__=init
    N=12; env,p=_duel(CK,opp,N,seed=seed)
    bots=[AllenBotV2(weights_path=NP,seed=e) for e in range(N)]; box={}
    for e,b in enumerate(bots): b.logits_from_features=lambda f,e=e:(box.__setitem__(e,np.array(f,np.float32).reshape(-1)),[np.zeros(n,np.float32) for n in b.nvec])[1]
    fresh=np.ones(N,bool); bad={}; n=0; worst=np.zeros(env.obs_dim); worst2=[]
    with torch.no_grad():
        for t in range(500):
            o=env.learner_obs(); raw=env.raw277; mw,sw,pb=(np.asarray(x) for x in env.vec.get_map_dynamic()); ai=env.get_arena_indices()
            for e in range(N):
                mi=env.arena_infos[ai[e]]
                if fresh[e]: bots[e].reset(); call_round_start(bots[e],mi)
                if not env.alive[e,0]: continue
                ms={"moving_walls":[{"wall_index":int(m["wall_index"]),"x":float(mw[e,i,0]),"y":float(mw[e,i,1])} for i,m in enumerate(mi.get("moving_walls",[]))],"broken_prop_ids":[str(q["id"]) for i,q in enumerate(mi.get("breakable_props",[])) if pb[e,i]>.5],"switch_cooldowns":sw[e].tolist()}
                b=bots[e]; b.observe_map(ms); b._held=bool(env.throw_held[e]) if not fresh[e] else False
                box.clear(); b.logits(np.array(raw[e,0])); d=np.abs(box[e]-o[e]); n+=1; worst=np.maximum(worst,d)
            P=[torch.softmax(x,-1) for x in p.actor_logits(torch.from_numpy(np.array(o)))]
            env.step(np.stack([torch.multinomial(x,1)[:,0].numpy() for x in P],-1)); fresh=np.array(env.ended); env.pop_infos()
    return n,worst
if __name__=="__main__":
    with get_context("spawn").Pool(4) as P: R=P.map(one,[("juker",1),("juker",2),("rival:chiraag",3),("rival:ian",4)])
    w=np.max([r[1] for r in R],0); print("decisions",sum(r[0] for r in R),"inputs that ever differ by >1e-3:",(w>1e-3).sum(),"max",w.max())
    i=np.nonzero(w>1e-3)[0]; print([(int(k),round(float(w[k]),3)) for k in i[:40]])
