import pickle,numpy as np
from collections import defaultdict
R=pickle.load(open("out/truth.pkl","rb")); RE=792
first=defaultdict(int); n=0; reasons=defaultdict(int)
for r in R:
    T=r["t"]; L=len(T)-1; seat=r["seat"]; prev=set(); start={}; ep=[]; lastdis=-999
    for t in range(L):
        ids={(b["id"]) for b in T[t][3]}
        for b in T[t][3]:
            if b["id"] not in prev:
                sp=float(np.hypot(b["vx"],b["vy"])); evs=tuple(sorted({e[0] for k in range(max(0,t-1),min(L,t+2)) for e in T[k][6]}&{"throw","disarm","clash","parry"}))
                first[b["state"],evs]+=1; start[b["id"]]=(t,b["state"],evs)
        prev=ids
        f=T[t][0]
        if f is None: continue
        if f[RE+3]>.5 and T[t][1]["alive"] and T[t][2]["alive"]: ep.append(t)
        elif ep:
            a,m=ep[0],len(ep); real=[T[k][1]["retrieving"] for k in ep]; ep=[]
            if m<8: continue
            b=[x for x in T[a][3] if x["owner_id"]==seat]
            s=start.get(b[0]["id"]) if b else None
            reasons["NEVER pulls" if not any(real) else "pulls", s[1:] if s else None]+=1
            if not any(real) and n<3:
                n+=1; print("never:",r["opp"],r["arena"],"hold from",a,"decisions",m,"disc id",b[0]["id"] if b else None,"born",s,"events of us/disc:",[(k,e) for k in range(s[0]-2 if s else a-60,a+3) for e in T[k][6]][:14])
print("discs first seen as:",dict(first)); print("long recall holds by how the disc started:"); [print(v,k) for k,v in sorted(reasons.items(),key=lambda z:-z[1])]
