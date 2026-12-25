import pickle,sys,numpy as np
from collections import defaultdict
R=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else "truth.pkl","rb"))
O,D=106,326; RE=792
flag=defaultdict(lambda:[0,0,0,0]) # tp fp fn tn
num=defaultdict(list); extra=defaultdict(list)
def F(n,inp,real):
    a=flag[n]; a[0 if inp and real else 1 if inp else 2 if real else 3]+=1
for r in R:
    T=r["t"]; wh=np.array(r["wh"],float); c=np.array(r["c"],float); L=len(T)-1
    ar=r["arena"]
    # true elapsed ticks
    el={}
    for who in (1,2):
        for k in ("dashing","slashing"):
            e=np.zeros(L,int)
            for t in range(L):
                e[t]=(e[t-1]+1 if t else 1) if T[t][who][k] else 0
            el[who,k]=e
    mw0=T[0][4]
    for t in range(L):
        f,me,he,bs,mw,nb,ev=T[t]
        if f is None or not(me["alive"] and he["alive"]): continue
        pm=np.array([me["x"],me["y"]]); ph=np.array([he["x"],he["y"]])
        gate=any(abs(a[1]-b[1])+abs(a[2]-b[2])>.2 for a,b in zip(mw,mw0))
        num["my position"].append(np.abs(c+f[0:2]*wh/2-pm).max()); num["enemy position"].append(np.abs(f[O:O+2]*wh-(ph-pm)).max())
        for who,nm,ix in ((1,"my",(9,10,11,12,6)),(2,"enemy",(O+10,O+11,O+12,O+13,O+7))):
            p=T[t][who]
            for k,i in zip(("dashing","slashing","stunned","falling"),ix): F(f"{nm} {k} flag",f[i]>.5,p[k])
            F(f"{nm} has disc",f[ix[4]]>.5,p["boomerangs_held"]>0)
        for who,nm,i,cd,full in ((1,"my","","",0),(2,"enemy","","",0)):
            a,b=(97,98) if who==1 else (O+24,O+25)
            if el[who,"dashing"][t]: num[f"{nm} dash elapsed (s)"].append(abs(f[a]*.2-el[who,"dashing"][t]/60))
            if el[who,"slashing"][t]: num[f"{nm} slash elapsed (share)"].append(f[b]); extra[f"{nm} slash real ticks"].append((el[who,"slashing"][t],round(float(f[b]),2)))
        # recall
        F("my recall flag",f[RE+3]>.5,me["retrieving"]); F("enemy recall flag",f[RE+5]>.5,he["retrieving"])
        # dash landing
        for who,nm,o in ((1,"my",102),(2,"enemy",O+38)):
            if T[t][who]["dashing"]:
                u=t
                while u<L and T[u][who]["dashing"]: u+=1
                if u<L and T[u][who]["alive"] and not T[u][who]["stunned"]:
                    end=np.array([T[u][who]["x"],T[u][who]["y"]]); pred=pm+f[o:o+2]*wh; e=np.linalg.norm(end-pred)
                    num[f"{nm} dash landing point (units)"].append(e); num[f"{nm} dash landing point, {'gate moved' if gate else 'gates at home'}"].append(e); extra["map dash"].append((ar,e))
                    num[f"{nm} dash time left (s)"].append(abs(f[o+2]*.2-(u-t)/60))
        # discs
        for s in range(12):
            g=f[D+s*37:D+(s+1)*37]
            if g[6]<.5: continue
            pd=pm+g[0:2]*wh; j=min(bs,key=lambda b:(b["x"]-pd[0])**2+(b["y"]-pd[1])**2+(0 if (b["owner_id"]==r["seat"])==(g[7]>.5) else 1),default=None)
            if j is None or np.hypot(j["x"]-pd[0],j["y"]-pd[1])>.05: extra["disc unmatched"].append(1); continue
            mine=j["owner_id"]==r["seat"]; st=j["state"].lower(); drop="drop" in st; extra["states"].append(st)
            F("disc mine flag",g[7]>.5,mine); F("disc dropped flag",g[9]>.5,drop); F("disc returning flag",g[8]>.5,"return" in st)
            F("disc can kill flag",g[14]>.5,not drop); F("ENEMY disc can kill me flag",g[15]>.5,(not drop) and not mine)
            if not drop and not mine and g[15]<.5: extra["slow live disc dist"].append(np.hypot(*(pd-pm))); extra["slow st"].append((st,round(float(np.hypot(j["vx"],j["vy"])),1)))
            if s<12: F("disc recalled flag (enemy's)" if not mine else "disc recalled flag (mine)",f[RE+15+2*s]>.5,(me if mine else he)["retrieving"] and "return" in st)
            if g[14]>.5:
                h=g[29:37]; tc=int(round(h[0]*30))
                # undisturbed: same id, same state, no deflect up to t+tc, nobody parried
                ok=t+max(tc,1)<L; path=None
                if ok and tc>0:
                    q=[next((b for b in T[t+k][3] if b["id"]==j["id"]),None) for k in range(tc+1)]
                    if all(x is not None and x["owner_id"]==j["owner_id"] and not x["just_deflected"] for x in q):
                        same=all(x["state"]==j["state"] for x in q)
                        pr=pm+h[6:8]*wh; e=np.hypot(q[-1]["x"]-pr[0],q[-1]["y"]-pr[1])
                        k0=("returning" if "return" in st else st)
                        num[f"disc prediction ({k0}, same state)" if same else f"disc prediction ({k0}, state changed)"].append(e)
                        if same:
                            num[f"disc prediction ({k0}) {'gate moved' if gate else 'gates home'}, crates broken {nb>0}"].append(e); num[f"disc prediction by map {ar}"].append(e); num[f"disc prediction by {'<=5' if tc<=5 else '6-15' if tc<=15 else '16-30'} ticks ahead"].append(e)
                        # would it hit a player standing here
                if not mine:
                    q=[next((b for b in T[t+k][3] if b["id"]==j["id"]),None) if t+k<L else None for k in range(31)]
                    n=next((k for k,x in enumerate(q) if x is None or x["owner_id"]!=j["owner_id"] or x["just_deflected"]),31)
                    dm=min([np.hypot(x["x"]-pm[0],x["y"]-pm[1]) for x in q[:n] if "drop" not in x["state"].lower()] or [99])
                    if n==31 or dm<.8316: F("disc will hit where I stand",h[2]>.5,dm<.8316)
print("rounds",len(R),"unmatched discs",len(extra["disc unmatched"]),"states",dict(zip(*np.unique(extra["states"],return_counts=True))))
print("\nFLAGS  input yes+real yes | input yes, real NO | input no, real YES | both no  -> false alarm share, missed share")
for k,a in flag.items(): print("%-32s %7d %6d %6d %7d   %.3f  %.3f"%(k,*a,a[1]/max(1,a[0]+a[1]),a[2]/max(1,a[0]+a[2])))
print("\nNUMBERS  n, median error, 90%, 99%, share off by >1")
for k,v in sorted(num.items()): v=np.array(v); print("%-62s %7d %.3f %.3f %.3f %.3f"%(k,len(v),*np.quantile(v,[.5,.9,.99]),(v>1).mean()))
x=np.array(extra["slow live disc dist"]); print("\nslow live enemy discs marked harmless:",len(x),"within 1 unit:",(x<1).sum(),"within 2:",(x<2).sum()); 
s=[a[0] for a in extra["slow st"]]; print(dict(zip(*np.unique(s,return_counts=True))),"speeds",np.quantile([a[1] for a in extra["slow st"]],[.1,.5,.9]) if s else "")
for nm in ("my","enemy"):
    d=defaultdict(list)
    for a,b in extra[f"{nm} slash real ticks"]: d[a].append(b)
    print(nm,"slash: real tick -> input",{k:round(float(np.mean(v)),2) for k,v in sorted(d.items())[:16]})
# deaths by slow discs
n=h=0; dist=[]
for r in R:
    T=r["t"]
    for t in range(1,len(T)):
        for e in T[t][6]:
            if e[0] in("kill","death") and e[3]=="boomerang":
                b=T[t-1][3]; v=e[2]; p=T[t-1][1] if v==r["seat"] else T[t-1][2]
                if p is None: continue
                q=[(np.hypot(x["x"]-p["x"],x["y"]-p["y"]),np.hypot(x["vx"],x["vy"])) for x in b if x["owner_id"]!=v]
                if q: n+=1; h+=min(q)[1]<=5.6961
            if e[0] in("kill","death") and e[3]=="slash":
                p,q=T[t-1][1],T[t-1][2]
                if p: dist.append(np.hypot(p["x"]-q["x"],p["y"]-q["y"]))
print("disc kills",n,"by a disc the input calls harmless (speed<5.7):",h); print("slash kills",len(dist),"distance 10/50/90/99%:",np.quantile(dist,[.1,.5,.9,.99]).round(2) if dist else "")
print("event kinds",dict(zip(*np.unique([e[0] for r in R for x in r["t"] for e in x[6]],return_counts=True))))
