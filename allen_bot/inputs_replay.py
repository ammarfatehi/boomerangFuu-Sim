"""D148: the corrected inputs for the rounds of inputs_truth.py, all rounds side by side as in training. usage: inputs_replay truth.pkl truth_fix.pkl [every n-th round]
Inputs 787.. of what is written: the discs' phase, age and top speed (12 each), for looking into errors."""
import pickle,sys,time,numpy as np
def replay(R):
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.features import FeatureExtractor,adapt_obs_277,oob_side_277
    from allen_bot.livemap import LiveMap
    from allen_bot.mapgrid import MapGrid
    from allen_bot.recall import RecallTracker
    infos,names=[],sorted({r["arena"] for r in R})
    for a in names:
        e=BoomerangFuEnv(arena_id=a,active_players=2,powerups_enabled=False); e.reset(seed=1); infos.append(e.get_map_info())
    M=len(R); ai=np.array([names.index(r["arena"]) for r in R]); mg,lm=MapGrid(infos),LiveMap(infos,M)
    wh,c=np.array([infos[a]["size"] for a in ai],np.float32),np.array([infos[a]["center"] for a in ai],np.float32)
    fe,rc=FeatureExtractor(M,frame_skip=2,oob=True,fix=True),RecallTracker(M,1/30)
    D=[[t for t in range(len(r["t"])-1) if r["t"][t][0] is not None] for r in R]; n=0; spent=0.0
    raw,held=np.zeros((M,277),np.float32),np.zeros(M,bool); mw,pb=lm.home[ai].copy(),np.zeros((M,lm.n_pr),np.float32)
    for q in range(max(len(d) for d in D)):
        alive=np.array([q<len(d) for d in D])
        for i in np.nonzero(alive)[0]:
            x=R[i]["t"][D[i][q]]; raw[i],held[i]=x[7][0],x[7][1]
            m,_,b=mg.dyn_from_map_state(ai[i],{"moving_walls":[dict(wall_index=w,x=u,y=v) for w,u,v in x[4]],"broken_prop_ids":x[7][2]}); mw[i],pb[i]=m,b
        t0=time.time(); o=np.clip(np.nan_to_num(adapt_obs_277(raw),nan=0.0,posinf=10.0,neginf=-10.0),-10.0,10.0)
        f=fe.transform(o,wh,alive_mask=alive,arena_walls=lm.sync(ai,mw,pb),arena_indices=np.arange(M),arena_centers=c,oob_side=np.nan_to_num(oob_side_277(raw)))
        g=rc.update(fe.raw,held,wh,alive,fix=fe.fix); fe.fix.note_recall(rc); spent+=time.time()-t0; n+=1
        for i in np.nonzero(alive)[0]:
            t=D[i][q]; x=R[i]["t"][t]; y=x[0].copy(); y[:787]=f[i,:787]; y[792:792+g.shape[1]]=g[i]
            y[-225:-225+36]=np.concatenate([fe.fix.phase[i],fe.fix.age[i],fe.fix.top[i]]); R[i]["t"][t]=(y,)+tuple(x[1:])
    print("%.1f ms a decision for %d rows"%(spent/n*1e3,M))
    return R
if __name__=="__main__":
    R=pickle.load(open(sys.argv[1],"rb"))[::int(sys.argv[3]) if len(sys.argv)>3 else 1]
    pickle.dump(replay(R),open(sys.argv[2],"wb"))
