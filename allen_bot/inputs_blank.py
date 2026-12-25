"""matches with input groups blanked (their average value) in the net: which ones does it need to win?"""
import sys,numpy as np
from multiprocessing import get_context
import os
O,OW,D,DW=106,44,326,37
opp=lambda a,b:[O+s*OW+i for s in range(5) for i in range(a,b)]; di=lambda a,b:[D+s*DW+i for s in range(12) for i in range(a,b)]
pic=lambda c:list(range(787+c*225,787+(c+1)*225))+list(range(1912+c*121,1912+(c+1)*121))
UN=[84,85,86,87,89,90,91,92,93,94,99,100,101]+list(range(102,106))+di(4,6)+[2521]+[7,8]  # hardly used
H=os.path.expanduser("~/bfu-field")
OPP={"juker":"juker","chiraag":f"{H}/chiraag|{H}/chiraag/chiraag_bot/entry.py:Entry","ian":f"{H}/ian|{H}/ian/ian_bot/agent.py:Bot"}
G={"nothing":[],"unused bundle":UN,"map position":[0,1],"own older frames":list(range(13,52)),"enemy older frames":opp(26,38),"disc older frames":di(17,29),
 "all older frames":list(range(13,52))+opp(26,38)+di(17,29),"map pictures":list(range(787,2517)),"route":list(range(2517,2521)),"wall+hazard rays":list(range(52,84)),"predictions":opp(38,44)+di(29,37)+list(range(102,106)),"recall inputs":list(range(2522,2561))}
def w(a):
    g,o,k=a
    import allen_bot.field_eval as F, allen_bot.submission_v2 as S
    old=F._C.get("old") or S.AllenBotV2.logits_from_features; F._C["old"]=old
    ix=np.array(G[g],int); mu=np.load("out/mu.npy")
    def h(self,f):
        f=np.array(f,np.float32); s=f.reshape(-1)
        if len(ix): s[ix]=mu[ix]
        return old(self,f)
    S.AllenBotV2.logits_from_features=h
    r=F._round(("nets/ML_s%d.npz"%(1+k%4//2),OPP[o],k,61000000+7*k,False)); return g,o,r[0]

if __name__=="__main__":
    Z=np.load("out/inp.npz"); F=np.concatenate([Z[k] for k in Z if k[0]=="m"]); mu=F.mean(0)
    for st,wd,n,ex in ((O,OW,5,4),(D,DW,12,6)):
        A=np.concatenate([F[F[:,st+s*wd+ex]>.5][:,st+s*wd:st+(s+1)*wd] for s in range(n)]).mean(0)
        for s in range(n): mu[st+s*wd:st+(s+1)*wd]=A
    np.save("out/mu.npy",mu); n=int(sys.argv[1]); g=sys.argv[2].split(",")
    with get_context("spawn").Pool(5) as P:
        R=P.map(w,[(a,o,k) for a in g for o in ("juker","chiraag","ian") for k in range(n)],chunksize=12)
    for a in g: print("%-22s"%a,*["%s %.3f"%(o,np.mean([r[2] for r in R if r[0]==a and r[1]==o])) for o in ("juker","chiraag","ian")],"mean %.3f"%np.mean([r[2] for r in R if r[0]==a]),"n",sum(r[0]==a for r in R))
