"""D148: the wrong inputs of D147 before and after the fix, against the simulator's own state. usage: inputs_fixcheck truth.pkl [truth_fix.pkl]"""
import pickle,sys,numpy as np
from collections import defaultdict
O,D,RE=106,326,792
def look(path):
    R=pickle.load(open(path,"rb")); S=defaultdict(list)
    for r in R:
        T=r["t"]; L=len(T)-1; wh=np.array(r["wh"],float); seat=r["seat"]; hold=[]; loose=set(); prev=set()
        for t in range(L):
            f,me,he,bs=T[t][:4]
            for b in bs:
                if b["id"] not in prev and any(e[0]=="disarm" for k in range(max(0,t-1),t+1) for e in T[k][6]): loose.add(b["id"])
                if b["id"] not in prev and any(e[0]=="throw" for k in range(max(0,t-1),t+1) for e in T[k][6]): loose.discard(b["id"])
            prev={b["id"] for b in bs}
            if f is None: continue
            on=f[RE+3]>.5 and me["alive"] and he["alive"]
            if on: hold.append(me["retrieving"])
            if hold and not on:
                if len(hold)>=8: S["long recalls that never pull"].append(not any(hold))
                hold=[]
            if not(me["alive"] and he["alive"]): continue
            if on: S["recall input on, no pull"].append(not me["retrieving"])
            for who,nm,p,i in ((1,"my",me,96),(2,"enemy",he,O+23)):
                x,y=f[i]*.66,max(p["slash_cd"],0)
                if y>.034: S[nm+" slash cd: says ready, is not"].append(x<=.001)
                if x>.034: S[nm+" slash cd: says not ready, is ready"].append(y<=.001)
                S[nm+" slash cd: off by >.05 s"].append(abs(x-y)>.05)
            for who,nm,o in ((1,"my",102),(2,"enemy",O+38)):
                if T[t][who]["dashing"]:
                    u=t
                    while u<L and T[u][who]["dashing"]: u+=1
                    if u<L and T[u][who]["alive"] and not T[u][who]["stunned"]:
                        S[nm+" dash landing, units off"].append(np.hypot(*(np.array([T[u][who]["x"]-me["x"],T[u][who]["y"]-me["y"]])-f[o:o+2]*wh)))
            for s in range(12):
                g=f[D+s*37:D+(s+1)*37]
                if g[6]<.5: continue
                px,py=me["x"]+g[0]*wh[0],me["y"]+g[1]*wh[1]; j=min(bs,key=lambda b:np.hypot(b["x"]-px,b["y"]-py),default=None)
                if j is None or np.hypot(j["x"]-px,j["y"]-py)>.05: continue
                kill=j["state"]!="dropped" and j["id"] not in loose
                S["disc that can kill, called harmless" if kill else "harmless disc, called deadly"].append((g[14]>.5)!=kill)
                if j["id"] in loose: S["disarmed disc called mine or the enemy's (not nobody's)"].append(abs(g[7]-.5)>.1)
                else: S["other disc called nobody's"].append(abs(g[7]-.5)<.1)
                if g[14]<.5 or j["id"] in loose: continue
                h=g[29:37]; tc=int(round(h[0]*30)); q=[next((b for b in T[t+k][3] if b["id"]==j["id"]),None) if t+k<L else None for k in range(31)]
                ok=lambda n:all(x is not None and not x["just_deflected"] for x in q[:n+1])
                mine=j["owner_id"]==seat; own=[T[min(t+k,L-1)][1 if mine else 2] for k in range(31)]
                if tc>0 and ok(tc):
                    e=np.hypot(q[tc]["x"]-me["x"]-h[6]*wh[0],q[tc]["y"]-me["y"]-h[7]*wh[1])
                    k0,k1=j["state"],q[tc]["state"]; rec=", recalled" if any(o["retrieving"] for o in own[:tc+1]) else ""
                    S["disc path, units off: "+("the turn falls in it" if (k0,k1)==("flying","returning") else "bounced off its way back" if (k0,k1)==("returning","flying") else k0 if k0==k1 else "other")+rec].append(e)
                n=next((k for k,x in enumerate(q) if x is None or x["just_deflected"]),31)
                if n==31 and not mine:
                    dm=min(np.hypot(x["x"]-me["x"],x["y"]-me["y"]) for x in q if x["state"]!="dropped") if any(x["state"]!="dropped" for x in q) else 99
                    S["will hit where I stand: missed" if dm<.8316 else "will hit where I stand: false alarm"].append((h[2]>.5)!=(dm<.8316))
                    if abs(h[1])<1.99: S["how near it comes, units off"].append(abs(min(dm,10)-h[1]*5) if dm<10 else 0)
    return S
if __name__=="__main__":
    from multiprocessing import get_context
    with get_context("spawn").Pool(2) as P: X=P.map(look,sys.argv[1:3])
    for k in sorted(set().union(*X)):
        row="%-58s"%k
        for S in X:
            v=np.array(S.get(k,[]),float)
            row+=("  n %6d  %.3f              "%(len(v),v.mean()) if len(v) and v.max()<=1 and set(np.unique(v))<={0,1} else "  n %6d  med %.2f >1: %.3f"%(len(v),np.median(v),(v>1).mean()) if len(v) else "  -")
        print(row)
