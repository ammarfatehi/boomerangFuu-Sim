"""D147: the calculated inputs of the match bot next to what the simulator really did.
Also written down: what the bot saw, so that inputs_replay.py (D148) can make the corrected inputs for the same rounds."""
import os,sys,pickle,numpy as np
from multiprocessing import get_context
H=os.path.expanduser("~/bfu-field")
OPP={"juker":"juker","ian":f"{H}/ian|{H}/ian/ian_bot/agent.py:Bot","chiraag":f"{H}/chiraag|{H}/chiraag/chiraag_bot/entry.py:Entry","ammar":None}
def match(a):
    opp,job,n=a
    import allen_bot.field_eval as F
    from pathlib import Path
    from tournament.submissions import find_submissions
    from bfu_sim.env import BoomerangFuEnv
    from training.map_info import call_round_start
    spec=OPP[opp]
    if spec is None: e=[x for x in find_submissions(Path(H))[0] if x["owner"]=="ammar"][0]; spec=f'{e["path"]}|{e["spec"]}'
    net,foe=F._make("nets/ML_s%d.npz"%(1+job%2),job,False),F._make(spec,1,True)
    box=[]; old=net.logits_from_features
    def hook(f): box.append(np.array(f,np.float32).reshape(-1)); return old(f)
    net.logits_from_features=hook; out=[]
    for k in range(n):
        kk=job*n+k; arena=F.EVENT_DUEL_MAPS[(kk//2)%6]; seat=kk%2
        e=BoomerangFuEnv(arena_id=arena,active_players=2,powerups_enabled=False,combat_delay_at_start_s=1.2)
        e.reset(seed=53000000+kk,options={"arena_id":arena,"active_players":2,"powerups_enabled":False,"spawn_jitter":1.5,"round_end_delay_s":1.45})
        mi=e.get_map_info(); net.seed=kk
        for b in (net,foe): b.reset(); call_round_start(b,mi)
        me,he=f"player_{seat}",f"player_{1-seat}"; tk=[]
        for t in range(2400):
            if len(e.agents)<2: break
            o=e.get_observations_version(2); ms=e.get_map_state(mi); s=e.get_snapshot()
            for b in (net,foe):
                if hasattr(b,"observe_map"): b.observe_map(ms)
            held=bool(getattr(net,"_held",False)); u=net.act(np.array(o[me],np.float32)); v=foe.act(np.array(o[he],np.float32))
            pl=s["players"]; q=lambda p:{z:p[z] for z in ("x","y","vx","vy","facing","alive","dashing","dash_cd","slashing","slash_cd","slash_timer","stunned","falling","retrieving","boomerangs_held")}
            f=box[-1] if box else None
            if f is not None: f=np.concatenate([f[:787],f[2517:],f[787+3*225:787+4*225],f[787:787+225]]).copy()
            box.clear()
            tk.append((f,q(pl[seat]),q(pl[1-seat]),[{z:b[z] for z in ("id","owner_id","x","y","vx","vy","state","just_deflected")} for b in s["boomerangs"]],
                       [(m["wall_index"],m["x"],m["y"]) for m in ms["moving_walls"]],len(ms["broken_prop_ids"]),[(z["type"],z.get("killer_id"),z.get("victim_id"),z.get("cause")) for z in s.get("events",[])],
                       None if f is None else (np.array(o[me],np.float32),held,ms["broken_prop_ids"])))
            e.step({me:u,he:v})
        s=e.get_snapshot(); tk.append((None,None,None,[],[],0,[(z["type"],z.get("killer_id"),z.get("victim_id"),z.get("cause")) for z in s.get("events",[])]))
        out.append(dict(opp=opp,arena=arena,seat=seat,wh=mi["size"],c=mi["center"],t=tk))
    return out
if __name__=="__main__":
    with get_context("spawn").Pool(6) as P: R=[r for x in P.map(match,[(o,j,12) for j in range(6) for o in OPP],chunksize=1) for r in x]
    pickle.dump(R,open("out/truth.pkl","wb")); print(len(R),"rounds",sum(len(r["t"]) for r in R),"ticks")
