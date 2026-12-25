import numpy as np, torch, sys, os
import allen_bot.menu as M, allen_bot.features as X
from allen_bot.policy import AllenPolicy
from allen_bot.recall import REC_ME,REC_OPP,REC_DISC
torch.set_num_threads(3)
Z=np.load("inp.npz"); m=[k for k in Z if k[0]=="m"]; F=np.concatenate([Z[k] for k in m]); T=np.concatenate([Z["T"+k[1:]] for k in m]); W=np.concatenate([[k.split("_")[1]]*len(Z[k]) for k in m])
tr=[k for k in Z if k[0]=="t"]; G=np.concatenate([Z[k] for k in tr]); WG=np.concatenate([[k.split("_")[1]]*len(Z[k]) for k in tr])
print(F.shape,G.shape)
S,O,OW,D,DW=0,106,44,326,37
g={}
n13=["x","y","vx","vy","facing","facing","has disc","charging","charge","dashing","slashing","stunned","falling"]
g["me: position on map"]=[0,1]; g["me: velocity"]=[2,3]; g["me: facing"]=[4,5]; g["me: has disc"]=[6]; g["me: charging, charge"]=[7,8]; g["me: dashing/slashing/stunned/falling flags"]=[9,10,11,12]
g["me: 3 older frames"]=list(range(13,52)); g["me: wall rays"]=list(range(52,84,2)); g["me: hazard rays"]=list(range(53,84,2)); g["zone radius, centre"]=[84,85,86]; g["players alive"]=[87]
for i,n in enumerate(["speed","nearest wall","nearest hazard","dist to zone centre","dist to zone edge","zone shrinking","zone shrink speed","dash cooldown","slash cooldown","dash elapsed","slash elapsed","time without disc","round clock","sudden death soon"]): g["me: "+n]=[88+i]
g["me: dash landing point"]=list(range(102,106))
def op(a,b): return ("opp",a,b)
def di(a,b): return ("disc",a,b)
for n,a,b in [("position",0,2),("velocity",2,4),("exists",4,5),("facing",5,7),("has disc",7,8),("charging, charge",8,10),("dash/slash/stun/fall flags",10,14),("distance+direction",14,17),("closing speed, facing dots",17,20),("in slash/lunge range flags",20,22),("dash+slash cooldown",22,24),("dash+slash elapsed",24,26),("3 older frames",26,38),("dash prediction",38,44)]: g["enemy: "+n]=op(a,b)
for n,a,b in [("position",0,2),("velocity",2,4),("acceleration",4,6),("exists",6,7),("mine",7,8),("returning, dropped",8,10),("distance+direction",10,13),("speed, lethal flags",13,16),("my facing dot",16,17),("3 older frames",17,29),("flight prediction",29,37)]: g["disc: "+n]=di(a,b)
g["box: shrinking flag"]=[770]; g["box: edges"]=[771,772,773,774]; g["out of box: me"]=[775,776]; g["out of box: enemies"]=list(range(777,787))
for c,n in enumerate(["wall","crate","switch","hazard","outside box"]): g["map picture: "+n]=list(range(787+c*225,787+(c+1)*225))+list(range(787+1125+c*121,787+1125+(c+1)*121))
g["route: direction to enemy/box"]=list(range(2517,2521)); g["route: slash hint"]=[2521]
g["button: held, seconds, pull, recalling, dead"]=list(range(2522,2527)); g["enemy recalling"]=list(range(2527,2537)); g["disc recalled, accel"]=list(range(2537,2561))
def cols(v,s): return [ (O+s*OW if v[0]=="opp" else D+s*DW)+i for i in range(v[1],v[2])]
rng=np.random.default_rng(0); I=rng.permutation(len(F))[:5000]; B=F[I]
M.NO_BLOCK=True
nets=[AllenPolicy.from_checkpoint(f"ml/ML_s{i}.pt",obs_dim=F.shape[1],actor_only=True).eval() for i in (1,2)]
M.NO_BLOCK=False
ok=np.stack(M.open_kinds(B),-1)[:,M.KIND]
M.NO_BLOCK=True
def P(b):
    out=[]
    with torch.no_grad():
        for n in nets:
            z=torch.cat([n.actor_logits(torch.from_numpy(b[i:i+500]))[0] for i in range(0,len(b),500)]).numpy(); z=np.where(ok,z,-1e8); e=np.exp(z-z.max(1,keepdims=True)); out.append(e/e.sum(1,keepdims=True))
    return out
p0=P(B); res=[]
def shuf(v,zero=False):
    b=B.copy()
    if isinstance(v,list): b[:,v]=b[rng.permutation(len(b))][:,v]
    else:
        ex=4 if v[0]=="opp" else 6; K=5 if v[0]=="opp" else 12
        r=[(np.nonzero(b[:,cols((v[0],ex,ex+1),s)[0]]>.5)[0],s) for s in range(K)]
        rows=np.concatenate([a for a,_ in r]); sl=np.concatenate([[s]*len(a) for a,s in r]).astype(int); base=(O+sl*OW if v[0]=="opp" else D+sl*DW)
        c=base[:,None]+np.arange(v[1],v[2]); val=b[rows[:,None],c]; b[rows[:,None],c]=val[rng.permutation(len(rows))]
    return b
for n,v in g.items():
    q=P(shuf(v)); tv=[np.abs(a-b).sum(1).mean()/2 for a,b in zip(p0,q)]
    c=v if isinstance(v,list) else cols(v,0)
    A=F if isinstance(v,list) else F[F[:,O+4 if v[0]=="opp" else D+6]>.5]
    sd=A[:,c].std(0); mode=np.mean([ (A[:,k]==np.median(A[:,k])).mean() for k in c])
    J=G if isinstance(v,list) else G[G[:,O+4 if v[0]=="opp" else D+6]>.5]
    d=[]
    for o in set(W):
        wa=W if isinstance(v,list) else W[F[:,O+4 if v[0]=="opp" else D+6]>.5]; wb=WG if isinstance(v,list) else WG[G[:,O+4 if v[0]=="opp" else D+6]>.5]
        d.append((A[wa==o][:,c].mean(0)-J[wb==o][:,c].mean(0))/np.maximum(sd,1e-3))
    d=np.abs(np.array(d)).mean(0).max()
    res.append((np.mean(tv),n,tv,(sd<1e-6).sum(),len(c),mode,d))
print("%-46s %6s %6s %6s dead/cols same%% train-vs-match(sd)"%("input","use","s1","s2"))
for r in sorted(res,key=lambda r:-r[0]): print("%-46s %.3f  %.3f  %.3f  %d/%d  %.0f%%  %.2f"%(r[1],r[0],r[2][0],r[2][1],r[3],r[4],100*r[5],r[6]))
print("constant inputs in a duel:",(F.std(0)<1e-6).sum(),"of",F.shape[1])
# cooldowns
a=T[:,5]>0; f=F[a]; t=T[a]
for nm,c,tc,full in [("my dash",95,1,.55),("my slash",96,2,.66),("enemy dash",O+22,3,.55),("enemy slash",O+23,4,.66)]:
    x=f[:,c]*full; y=np.maximum(t[:,tc],0); print("%-12s real>0: %.3f  input says ready but it is not: %.3f of those | input says not ready but it is: %.3f | mean abs err when either>0 %.3f s, max real %.2f"%(nm,(y>.02).mean(),((x<=.02)&(y>.04)).sum()/max(1,(y>.04).sum()),((x>.04)&(y<=.02)).sum()/max(1,(y<=.02).sum()),np.abs(x-y)[(x>.02)|(y>.02)].mean(),y.max()))
np.save("cd.npy",np.c_[f[:,[95,96,O+22,O+23,9,10,11,6]],t])
