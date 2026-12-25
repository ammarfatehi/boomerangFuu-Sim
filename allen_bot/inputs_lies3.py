import pickle,numpy as np
from collections import defaultdict
R=pickle.load(open("truth.pkl","rb")); O,D,RE=106,326,792
C=defaultdict(lambda: defaultdict(int)); shown=0
for r in R:
    T=r["t"]; L=len(T)-1; wh=np.array(r["wh"],float); run=0
    for t in range(1,L):
        f,me,he,bs,mw,nb,ev=T[t]
        for who,nm in ((1,"my"),(2,"enemy")):
            p,p0=T[t][who],T[t-1][who]
            if p["dashing"] and not p0["dashing"]:
                u=t
                while u<L and T[u][who]["dashing"]: u+=1
                if u<L and T[u][who]["alive"]:
                    near=min(np.hypot(T[k][1]["x"]-T[k][2]["x"],T[k][1]["y"]-T[k][2]["y"]) for k in range(t,u+1))
                    C[nm+" dash end"][("stunned" if T[u][who]["stunned"] else "ok")+(" touched enemy" if near<1.15 else " no contact")]+=1
                    C[nm+" dash ticks"][u-t]+=1
        if f is None or not(me["alive"] and he["alive"]): run=0; continue
        for nm,p,sf,hd in (("my",me,10,6),("enemy",he,O+11,O+7)):
            if f[sf]>.5 and not p["slashing"]: C[nm+" slash flag without slash"][("armed" if f[hd]>.5 else "UNARMED")+(" stunned" if p["stunned"] else "")]+=1
            if f[sf]>.5 and p["slashing"]: C[nm+" real slash"]["armed" if f[hd]>.5 else "UNARMED"]+=1
        # own recall by input time
        pull=f[RE+2]
        if f[RE+3]>.5:
            mine=[b for b in bs if b["owner_id"]==r["seat"]]
            C["my recall: disc state x really"][(mine[0]["state"] if mine else "none", "pull>0" if pull>0 else "pull0", bool(me["retrieving"]))]+=1
    # one trace
    if shown<2:
        for t in range(1,L):
            f=T[t][0]
            if f is not None and f[RE+3]>.5 and f[RE+2]>0 and not T[t][1]["retrieving"]:
                print("trace",r["arena"],t)
                for k in range(max(0,t-26),min(L,t+14),2):
                    g=T[k][0] if T[k][0] is not None else T[k+1][0]; m=T[k][1]; b=[(x["state"],round(x["x"]-m["x"],1),round(x["y"]-m["y"],1),round(float(np.hypot(x["vx"],x["vy"])),1)) for x in T[k][3] if x["owner_id"]==r["seat"]]
                    print(k,"held %.0f t %.2f pull %.2f rec %.0f dead %.0f"%tuple(g[RE:RE+5]) if g is not None else "","real",m["retrieving"],"held discs",m["boomerangs_held"],"dash",m["dashing"],"stun",m["stunned"],b)
                shown+=1; break
for k,v in C.items(): print(k,dict(sorted(v.items(),key=lambda z:-z[1])[:12]))
# disc state changes: what happens around flying->returning and returning->flying
S=defaultdict(int); age=[]; 
for r in R:
    T=r["t"]; born={}
    for t in range(1,len(T)-1):
        a={b["id"]:b for b in T[t-1][3]}
        for b in T[t][3]:
            p=a.get(b["id"])
            if p is None: born[b["id"]]=t; continue
            if p["state"]!=b["state"]:
                own=T[t][1] if b["owner_id"]==r["seat"] else T[t][2]
                S[p["state"]+"->"+b["state"],"owner recalling" if own["retrieving"] else "no recall","deflected" if b["just_deflected"] else ""]+=1
                if b["state"]=="returning" and p["state"]=="flying" and b["id"] in born: age.append((t-born[b["id"]],float(np.hypot(p["vx"],p["vy"]))))
for k,v in sorted(S.items(),key=lambda z:-z[1])[:16]: print(v,k)
a=np.array(age); print("flying->returning: ticks since throw 10/50/90%",np.quantile(a[:,0],[.1,.5,.9]),"speed",np.quantile(a[:,1],[.1,.5,.9]).round(1))
