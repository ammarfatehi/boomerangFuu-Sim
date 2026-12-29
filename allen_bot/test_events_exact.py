"""D214: python -m allen_bot.test_events_exact ROUNDS [SEED]   or pytest. Every event of the grid against the game's own log and state, tick by tick. Fighters that press at random but walk at each other, so that everything happens often."""
import sys, collections, numpy as np
from multiprocessing import get_context
def ev(s,typ,who,key="killer_id"): return any(e["type"]==typ and e.get(key)==who for e in s["events"])
def go(job):
    arena,seed,rounds=job
    import json
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.situations import Situations, ONCE2, game_log
    from allen_bot.physics import ArenaWalls
    from allen_bot.features import adapt_obs_277, oob_side_277
    rng=np.random.default_rng(seed); env=BoomerangFuEnv(arena_id=arena,active_players=2,combat_delay_at_start_s=1.2); C=collections.Counter(); bad=[]
    a=json.load(open(f"data/arenas/{arena}.json")); b=a["bounds"]; wh=np.array([[b["max_x"]-b["min_x"],b["max_y"]-b["min_y"]]],np.float32); c=np.array([[(b["max_x"]+b["min_x"])/2,(b["max_y"]+b["min_y"])/2]],np.float32); lv=[[(s["x"],s["y"]) for s in a["switches"]]]
    for rnd in range(rounds):
        env.reset(seed=int(rng.integers(2**31)),options={"arena_id":arena,"active_players":2,"spawn_jitter":1.5,"powerups_enabled":False}); core=env.core if hasattr(env,"core") else env._core if hasattr(env,"_core") else env._sim; sp={}; mi=env.get_map_info(); W=ArenaWalls.from_map_info(mi); E=[Situations(1,wh,c,[W],start_s=0.0,levers=lv) for _ in (0,1)]; old=env.get_snapshot(); btn=np.zeros((2,3)); mv=np.zeros((2,2)); act=np.zeros(2)
        for t in range(2400):
            P=old["players"][:2]; A={}
            for s in (0,1):
                if t%6==0:
                    d=np.array([P[1-s]["x"]-P[s]["x"],P[1-s]["y"]-P[s]["y"]]); r=rng.random()
                    if r>.75 and lv[0]: q=np.array(lv[0]); k=np.hypot(*(q-[P[s]["x"],P[s]["y"]]).T).argmin(); d=q[k]-[P[s]["x"],P[s]["y"]]
                    mv[s]=d/max(np.hypot(*d),1e-6)+rng.normal(0,.5,2); mv[s]/=max(1,np.hypot(*mv[s])); btn[s]=[rng.random()<.35,rng.random()<.1,rng.random()<.15]
                if f"player_{s}" in env.agents: A[f"player_{s}"]=np.array([*mv[s],*btn[s]],np.float32)
            if len(A)<2: break
            env.step(A); now=env.get_snapshot(); Q=now["players"][:2]
            if not (Q[0]["alive"] and Q[1]["alive"]):
                x=np.asarray(core.get_tick_extra())
                for i in (0,1):
                    v=any(e["type"]=="kill" and e["killer_id"]==i and e["victim_id"]==1-i and e["cause"]=="boomerang" for e in now["events"]) and any(d["owner_id"]==i and d["bounces"]>0 and d["state"]!="dropped" for d in old["boomerangs"]); r=x[i,6]>0; C["bank","both" if v and r else "game only" if v else "ours only" if r else "-"]+=1
                    if v!=r: bad.append(("bank","game" if v else "ours",arena,rnd,t,i,[(d["owner_id"],d["bounces"],d["state"]) for d in old["boomerangs"]],[(d["owner_id"],d["bounces"],d["state"]) for d in now["boomerangs"]]))
                break
            o=env.get_observations_version(2); o=np.stack([np.asarray(o[f"player_{s}"],np.float32) for s in (0,1)])[None]
            side=oob_side_277(o); o=np.nan_to_num(adapt_obs_277(o)).copy()
            dyn=(np.zeros((1,1,2)),np.array([now.get("switch_cooldowns",[]) or [0.0]]),1.0*(np.arange(max(1,len(a["breakable_props"])))[None]<len(now.get("broken_prop_ids",[]))))
            G=game_log(np.asarray(core.get_tick_stats())[None],np.asarray(core.get_tick_extra())[None])
            for s in (0,1):
                R=E[s].terms(o[:,[s,1-s]],np.zeros(1,int),[*ONCE2,"time@out","time@his_out"],np.zeros(1,bool),np.array([ev(now,"parry",s)]),side[:,[s,1-s]],dyn,np.zeros(1,bool),G[:,[s,1-s]]); h=1-s
                held=lambda S,i:S["players"][i]["boomerangs_held"]; T={}
                for i,pre in ((s,""),(h,"his_")):
                    T[pre+"dash"]=ev(now,"dash",i); T[pre+"slash"]=ev(now,"slash",i); T[pre+"throw"]=ev(now,"throw",i); T[pre+"punch"]=now["players"][i]["is_disarming"] and (not old["players"][i]["is_disarming"] or now["players"][i]["slash_cd"]>old["players"][i]["slash_cd"]+1e-4)
                    T[pre+"disarmed"]=ev(now,"disarm",i,"victim_id") and held(now,i)<held(old,i)
                T["catch"]=held(now,s)>held(old,s) and len(now["boomerangs"])<len(old["boomerangs"])+sum(e["type"]=="throw" for e in now["events"]); T["parry"]=ev(now,"parry",s); T["hurt"]=Q[s]["is_stunned"] and not P[s]["is_stunned"]; T["stun"]=Q[h]["is_stunned"] and not P[h]["is_stunned"]; T["crate"]=len(now.get("broken_prop_ids",[]))>len(old.get("broken_prop_ids",[]))
                T["time@out"]=Q[s]["out_of_bounds"]; T["time@his_out"]=Q[h]["out_of_bounds"]
                dist=np.hypot(Q[0]["x"]-Q[1]["x"],Q[0]["y"]-Q[1]["y"]); att=lambda p:p["slashing"] or p["is_disarming"] or p["is_lunging"]; wh_=False
                for kind,start,on in (("d",T["his_dash"],Q[h]["dashing"]),("a",T["his_slash"] or T["his_punch"],att(Q[h]))):
                    x=sp.get((s,kind))
                    if x is not None:
                        x=[min(x[0],dist),x[1] or Q[s]["is_stunned"]]; sp[s,kind]=x
                        if not on or start: wh_|=x[0]<4 and not x[1]; sp[s,kind]=None
                    if start: sp[s,kind]=[dist,Q[s]["is_stunned"]]
                T["whiff"]=wh_; x=sp.get((s,"m")); good=T["parry"] or Q[h]["is_stunned"]; ms=False
                if x is not None:
                    x=[x[0] or good]; sp[s,"m"]=x
                    if not att(Q[s]) or T["slash"] or T["punch"]: ms=not x[0]; sp[s,"m"]=None
                if T["slash"]: sp[s,"m"]=[good]
                T["miss"]=ms; B=lambda S,w:[d for d in S["boomerangs"] if d["owner_id"]==w]; T["recall"]=any(d["returning"] for d in B(now,s)) and not any(d["returning"] for d in B(old,s))
                gd=min([np.hypot(d["x"]-Q[s]["x"],d["y"]-Q[s]["y"]) for d in B(now,h) if d["state"]!="dropped"],default=1e9); x=sp.get((s,"g"),[1e9,False])
                T["graze"]=x[0]<1.5 and x[0]<gd<1e8 and not x[1]; sp[s,"g"]=[gd,(x[1] and gd<1e8) or T["graze"]]
                T["bounce"]=any(d["bounces"]>next((z["bounces"] for z in old["boomerangs"] if z["id"]==d["id"]),0) for d in B(now,s))
                if {d["id"] for d in B(old,s)}-{d["id"] for d in B(now,s)}: T["bounce"]=None  # parried and caught in the same tick: the state does not say
                T["clash"]=any(e["type"]=="clash" for e in now["events"]) or (T["hurt"] and T["stun"])
                for i,k in ((s,"throw_clash"),(h,"his_throw_clash")):
                    if ev(now,"throw",i): sp[s,k]=t
                    T[k]=T["clash"] and t-sp.get((s,k),-99)<=20
                T["lever"]=T["his_lever"]=None; anyl=any(x>y+1e-3 for x,y in zip(now.get("switch_cooldowns",[]),old.get("switch_cooldowns",[]))); T["lever or his_lever"]=anyl; R["lever or his_lever"]=np.maximum(R["lever"],R["his_lever"])
                for k,v in T.items():
                    if v is None: continue
                    r=bool(R[k][0]>0); C[k,"both" if v and r else "game only" if v else "ours only" if r else "-"]+=1
                    if bool(v)!=r and len(bad)<400: bad.append((k,"game" if v else "ours",arena,rnd,t,s,[e["type"]+str(e.get("killer_id"))+str(e.get("victim_id")) for e in now["events"]],"held",held(old,s),held(now,s),"stunned",P[s]["is_stunned"],Q[s]["is_stunned"],"slashing",P[s]["slashing"],Q[s]["slashing"],"his held",held(old,h),held(now,h)))
            old=now
    return C,bad
MAPS=("rooms","maze","enclosed","square","temple","pinball")


def test_every_event_is_the_games_own():
    """Allen: "Our event counts needs to be perfect." Not one too many or too few, in the very tick, on every map; and everything did happen."""
    import pytest
    from bfu_sim._sim_core import SimCore
    if not hasattr(SimCore,"get_tick_extra"): pytest.skip("simulator without get_tick_extra: build it from this branch")
    with get_context("spawn").Pool(3) as P: R=P.map(go,[(m,1,8) for m in MAPS],chunksize=1)
    C=sum((r[0] for r in R),collections.Counter()); assert not [b for r in R for b in r[1]] and all(C[k,"both"] for k in dict.fromkeys(k for k,_ in C) if "disarmed" not in k and "throw_clash" not in k and k!="parry"), C


def test_the_counters_follow_the_swapped_seats():
    """In a match we play from the second seat the punch is still ours: whoever is counted for it is the one whose arm is out."""
    import os, pytest
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore,"get_tick_extra"): pytest.skip("simulator without get_tick_extra: build it from this branch")
    os.environ.setdefault("ALLEN_ARENAS",",".join(MAPS))
    from allen_bot.env import AllenVecEnv
    from allen_bot.seatflip import SeatFlip
    env=AllenVecEnv(num_envs=32,learner_seats=1,active_players=2,seed=5,obs_version=2,frame_skip=2,seat_flip=0.5); v=env.vec; assert isinstance(v,SeatFlip); f=env.seat_flip; rng=np.random.default_rng(0); n=[0,0]
    old=np.asarray(v.get_observations())[:,:2,10]>.5
    for t in range(900):
        a=np.zeros((32,6,5),np.float32); a[:,:2,:2]=rng.uniform(-1,1,(32,2,2)); a[:,0,3]=rng.random(32)<.1  # only the first seat, ours, attacks or dashes
        a[:,0,4]=rng.random(32)<.1; a[:,0,2]=rng.random(32)<.2; out=v.step(a,np.zeros((32,6),np.int32)); x=v.get_tick_extra(); assert not x[:,1,0].any(); st=np.asarray(out[6]); assert not st[:,1,[12,13,14]].any()
        n[0]+=int(x[f,0,0].sum()); n[1]+=int(x[~f,0,0].sum())
    assert min(n)>10


def test_a_saved_round_counts_the_same():
    """demo.py, on rounds as the playtest server saves them: every event once, at the place where it happened, and nothing from before GO."""
    import json
    from bfu_sim.env import BoomerangFuEnv
    from allen_bot.demo import IDX, GRID, count
    rng=np.random.default_rng(4); n=collections.Counter(); at={k:i for i,k in enumerate(GRID)}
    for arena in ("maze","square"):
        env=BoomerangFuEnv(arena_id=arena,active_players=2); a=json.load(open(f"data/arenas/{arena}.json"))
        for _ in range(3):
            env.reset(seed=int(rng.integers(2**31)),options={"arena_id":arena,"active_players":2,"powerups_enabled":False}); F=[env.get_snapshot()]
            for t in range(1500):
                if len(env.agents)<2: break
                P=F[-1]["players"]; d=np.array([P[1]["x"]-P[0]["x"],P[1]["y"]-P[0]["y"]]); d/=max(np.hypot(*d),1e-6)
                env.step({f"player_{i}":np.array([*(d*(1-2*i)+rng.normal(0,.6,2)).clip(-1,1),*(rng.random(3)<(.3,.1,.1))],np.float32) for i in (0,1)}); F.append(env.get_snapshot())
            both=lambda f:f["players"][0]["alive"] and f["players"][1]["alive"]; K=[f for f in F if f["tick"]>72 and both(f)]; C=count({"arena":a,"frames":F},None)
            i=F.index(K[-1]); K+=F[i+1:i+2]; near=lambda f:np.hypot(f["players"][0]["x"]-f["players"][1]["x"],f["players"][0]["y"]-f["players"][1]["y"])<4.5
            for s in (0,1):
                for k in ("dash","slash","throw","parry"):
                    if k in at: want=sum(ev(f,k,s) for f in K); assert C[s][at[k]]==want,(arena,k); n[k]+=want
                    if k+"@near" in at: want=sum(ev(f,k,s) and near(f) for f in K[:-1]); assert abs(C[s][at[k+"@near"]]-want)<=ev(K[-1],k,s),(arena,k); n[k+"@near"]+=want
    assert n["dash"]>20 and n["slash"]>5 and n["throw"]>10 and n["dash@near"]>5


if __name__=="__main__":
    with get_context("spawn").Pool(6) as P: R=P.map(go,[(m,int(sys.argv[2]) if len(sys.argv)>2 else 1,int(sys.argv[1])) for m in MAPS],chunksize=1)
    C=sum((r[0] for r in R),collections.Counter()); ks=dict.fromkeys(k for k,_ in C)
    print(f"{'event':20s} both  game only  ours only"); [print(f"{k:20s} {C[k,'both']:5d} {C[k,'game only']:6d} {C[k,'ours only']:8d}") for k in ks]
    seen=collections.Counter()
    for r in R:
        for b in r[1]:
            if seen[b[:2]]<4: seen[b[:2]]+=1; print(*b)
