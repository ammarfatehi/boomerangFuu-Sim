import pickle,numpy as np
from collections import defaultdict
R=pickle.load(open("truth.pkl","rb"))
O,D=106,326; RE=792
A=defaultdict(list); B=defaultdict(lambda:[0,0]); H=defaultdict(list)
K=[]
for r in R:
    T=r["t"]; wh=np.array(r["wh"],float); L=len(T)-1
    for who,nm,o,sf in ((1,"my",102,10),(2,"enemy",O+38,O+11)):
        t0=None; sl0=None
        for t in range(L):
            p=T[t][who]; f=T[t][0]
            # slash flag episodes
            if f is not None and T[t][1]["alive"] and T[t][2]["alive"]:
                on=f[sf]>.5
                if on and not p["slashing"]:
                    b=next((k for k in range(1,40) if t-k>=0 and T[t-k][who]["slashing"]),99); A[nm+" flag on, ticks since real slash ended"].append(b)
                    B[nm+" flag on but no slash: stunned"][int(p["stunned"])]+=1
            if p["dashing"]:
                if t0 is None: t0=t
                if f is None or not T[t][1]["alive"] or not T[t][2]["alive"]: continue
                u=t
                while u<L and T[u][who]["dashing"]: u+=1
                q=T[u][who] if u<L else None
                if q is None or not q["alive"]: continue
                pm=np.array([T[t][1]["x"],T[t][1]["y"]]); e=np.linalg.norm(np.array([q["x"],q["y"]])-pm-f[o:o+2]*wh)
                why="cut short" if u-t0<11 else "stunned at end" if q["stunned"] else "full"
                if q["slashing"]: why="ended in slash"
                H[nm,"end:"+why].append(e)
                if why=="full":
                    H[nm,"full, dash tick %02d"%(t-t0+1)].append(e); H[nm,"full, wall_hit input %d"%(f[o+(3 if who==1 else 5)]>.5)].append(e)
                    H[nm,"full "+r["arena"]].append(e)
            else: t0=None
    # recall
    run=0
    for t in range(L):
        f,me,he,bs,mw,nb,ev=T[t]
        if f is None or not(me["alive"] and he["alive"]): continue
        on=f[RE+3]>.5; run=run+1 if on else 0
        if on: B["my recall flag, pull input>0 : really pulling" if f[RE+2]>0 else "my recall flag, pull input 0 : really pulling"][int(me["retrieving"])]+=1
        eon=f[RE+5]>.5; et=f[RE+6]
        if eon: B["enemy recall flag, on for %s : really pulling"%("<.25s" if et<.25 else ">=.25s")][int(he["retrieving"])]+=1
        elif he["retrieving"]:
            why="slashing" if f[O+11]>.5 else "holds disc" if f[O+7]>.5 else "dash/stun/fall" if f[O+10]>.5 or f[O+12]>.5 or f[O+13]>.5 else "moving %.0f"%min(3,np.hypot(he["vx"],he["vy"])) 
            A["missed enemy recall because"].append(why)
        # returning disc prediction errors: owner recall? owner moving?
        pm=np.array([me["x"],me["y"]])
        for s in range(12):
            g=f[D+s*37:D+(s+1)*37]
            if g[6]<.5 or g[14]<.5: continue
            pd=pm+g[0:2]*wh; j=min(bs,key=lambda b:(b["x"]-pd[0])**2+(b["y"]-pd[1])**2)
            own=me if j["owner_id"]==r["seat"] else he
            h=g[29:37]; tc=int(round(h[0]*30))
            if tc<1 or t+tc>=L: continue
            q=[next((b for b in T[t+k][3] if b["id"]==j["id"]),None) for k in range(tc+1)]
            if not all(x is not None and x["owner_id"]==j["owner_id"] and not x["just_deflected"] for x in q): continue
            pr=pm+h[6:8]*wh; e=np.hypot(q[-1]["x"]-pr[0],q[-1]["y"]-pr[1]); st=j["state"]
            if q[-1]["state"]!=st: H["disc",st+" -> "+q[-1]["state"]].append(e); continue
            o2=T[t+tc][1] if own is me else T[t+tc][2]; mv=np.hypot(o2["x"]-own["x"],o2["y"]-own["y"])
            H["disc",st+(" owner recalls" if own["retrieving"] else " no recall")+(", owner moved >1" if mv>1 else ", owner still")].append(e)
for k,v in A.items():
    x,n=np.unique(v,return_counts=True); print(k,dict(sorted(zip(x.tolist(),n.tolist()),key=lambda z:-z[1])[:14]))
for k,v in sorted(B.items()): print("%-62s no %6d yes %6d"%(k,*v))
for k,v in sorted(H.items()): print("%-55s n %5d median %.2f 90%% %.2f  >1: %.2f"%(" ".join(k),len(v),np.median(v),np.quantile(v,.9),np.mean(np.array(v)>1)))
