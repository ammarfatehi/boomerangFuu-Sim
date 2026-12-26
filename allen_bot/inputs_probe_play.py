"""D153: training play of a net with candidate inputs, and what happened next. usage: inputs_probe_play.py NET.pt OUT.npz POOLNET_s5.pt"""
import sys,copy,numpy as np,torch
from multiprocessing import get_context
KEEP=2; ENVS=80
def run(a):
    ck,opp,seed,steps,side=a
    torch.set_num_threads(1)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy
    from allen_bot.snapshot import SnapshotPool,pool_member
    from allen_bot.menu import ckpt_has_menu
    from allen_bot import killsense as K
    from allen_bot.features import SLASH_CD_S,READY_S
    env=AllenVecEnv(num_envs=ENVS,learner_seats=1,active_players=2,seed=seed,obs_version=2,frame_skip=2,oob_feats=True,grid_feats=True,path_feats=True,seat_swap=0.0,seat_flip=float(side),recall_feats=True,menu=True,true_inputs=True)
    env.shaping_scale=0.0; env.fe.want_kill=True
    pa=AllenPolicy.from_checkpoint(ck,obs_dim=env.obs_dim,critic_priv_dim=env.priv_dim,device="cpu"); pa.eval()
    pool=SnapshotPool(copy.deepcopy(pa),"cpu",seed=seed); pool.add_net(pool_member(opp,obs_dim=env.obs_dim,device="cpu")); env.pool,env.snapshot_prob=pool,1.0
    for e in range(ENVS): env._draw_opponents(e)
    env._refresh_features(np.ones(ENVS,bool)); obs=env.learner_obs(); gen=torch.Generator().manual_seed(seed)
    X,C,W,G,E,Q=[],[],[],[],[],[]; rnd=np.arange(ENVS); nr=ENVS
    for t in range(steps):
        fe=env.fe; raw=fe.raw; ai=env.get_arena_indices(); wh=env.arena_wh[ai]; r=np.arange(ENVS)
        me=raw[:,0:13]; o=raw[:,14:29]; pid=np.clip(np.rint(o[:,14]).astype(int),0,5); ok=(o[:,4]>.5)&env.alive.reshape(-1)
        d=np.linalg.norm(o[:,:2]*wh,axis=-1); u=o[:,:2]*wh/np.maximum(d,1e-5)[:,None]
        ocd=fe.opp_slash_cd[r,pid]; ocan=ok&(ocd*SLASH_CD_S<=READY_S[2])&(o[:,12]<.5)&(o[:,13]<.5)&(o[:,8]<.5)
        # the mirror: how long I have to react to a slash of his now
        mirror=np.full(ENVS,18.,np.float32); clear=np.zeros(ENVS,bool)
        c=env.arena_centers[ai]+me[:,:2]*wh*.5; q=np.nonzero(ok)[0]
        if q.size:
            hit,dist=env.live.cast(q,c[q,0],c[q,1],u[q,0],u[q,1],np.maximum(d[q]-K.BODY,1e-3).astype(np.float32),K.LINE_R)[:2]; clear[q]=~(hit&(d[q]>K.BODY))
        q=np.nonzero(ocan&(o[:,7]>.5)&clear&(d<K.NEAR))[0]
        if q.size:
            hm=np.zeros((q.size,13),np.float32); hm[:,2:4]=o[q,2:4]; hm[:,4:6]=o[q,5:7]; hm[:,6:13]=o[q,7:14]
            he=np.zeros((q.size,14),np.float32); he[:,2:4]=me[q,2:4]; he[:,5:7]=me[q,4:6]; he[:,7:14]=me[q,6:13]
            x=K.inputs(d[q],-u[q],hm,fe.opp_dash_cd[q,pid[q]],fe.opp_slash_elap[q,pid[q]],he,fe.self_dash_cd[q],fe.self_slash_cd[q]); mirror[q]=K.ticks_left(K.chance(x))
        if t%KEEP==0:
            X.append(np.concatenate([obs[:,:787],obs[:,2517:]],-1).astype(np.float32)); W.append(wh.astype(np.float32)); G.append(rnd.copy()); Q.append(np.full(ENVS,t))
        C.append(np.stack([fe.can_slash,fe.can_throw,fe.kill_ticks/18,ocan,mirror/18,clear,me[:,11]>.5,o[:,12]>.5,ok,fe.fix.stun_left[r,np.clip(np.rint(raw[:,13]).astype(int),0,5)]/41,fe.fix.stun_left[r,pid]/41*ok],-1).astype(np.float32))
        with torch.no_grad(): lg=pa.actor_logits(torch.as_tensor(obs)); act=torch.stack([torch.multinomial(torch.softmax(z,-1),1,generator=gen)[:,0] for z in lg],-1).numpy()
        obs,*_=env.step(act)
        for i in env.pop_infos():
            e=i["env"]; E.append((rnd[e],t+1,i["win"],i["kills"],i.get("draw",0))); rnd[e]=nr; nr+=1
    return dict(X=np.array(X),C=np.array(C),W=np.array(W),G=np.array(G),Q=np.array(Q)),E,(ck,opp,seed,side)
if __name__=="__main__":
    ck,out=sys.argv[1:3]; X=sys.argv[3]
    jobs=[(ck,o,770000+100*i+s,900,s) for i,o in enumerate(("mickbot","juker",X,X.replace("_s5","_s2"),X.replace("_s5","_s1"))) for s in(0,1)]
    F=dict(X=[],C=[],W=[],g=[],left=[],win=[],kill=[],stun=[],opp=[]); base=0
    with get_context("spawn").Pool(5) as P:
        for D,E,j in P.imap(run,jobs,chunksize=1):
            end={r:(t,w,k) for r,t,w,k,_ in E}; T=D["C"].shape[0]
            # ticks a stun still lasts (truth, from what followed)
            st=np.zeros((T,ENVS,2),np.float32)
            for c in(0,1):
                f=D["C"][:,:,6+c]>.5; n=np.zeros(ENVS)
                for t in range(T-1,-1,-1): n=np.where(f[t],n+1,0); st[t,:,c]=n
            for k in range(len(D["X"])):
                t=k*KEEP; g=D["G"][k]; m=np.array([x in end for x in g])&(D["C"][t,:,8]>.5)
                F["X"].append(D["X"][k][m]); F["C"].append(D["C"][t][m]); F["W"].append(D["W"][k][m]); F["g"].append(base+g[m]); F["stun"].append(st[t][m]); F["opp"].append(np.full(m.sum(),("mickbot","juker","self").index(j[1]) if j[1] in("mickbot","juker","self") else 3))
                F["left"].append(np.array([end[x][0]-t for x in g[m]])); F["win"].append(np.array([end[x][1] for x in g[m]])); F["kill"].append(np.array([end[x][2] for x in g[m]]))
            base+=100000; print(j,"rounds",len(E),"win %.2f"%np.mean([e[2] for e in E]),flush=True)
    F={k:np.concatenate(v) for k,v in F.items()}; np.savez(out,**F); print({k:v.shape for k,v in F.items()})
