# the stun clock next to the truth
import pickle,numpy as np,os,sys
from collections import Counter,defaultdict
from allen_bot.inputfix import ObsFix
from allen_bot.features import adapt_obs_277
SK=int(sys.argv[1]); R=pickle.load(open(os.path.expanduser("~/src/bfu-fix/out/truth_fix.pkl"),"rb")); err=[]; bad=Counter(); ex=[]; first=defaultdict(Counter)
for r in R:
    fx=ObsFix(1,SK/60); T=r["t"]; L=len(T)-1; wh=np.array([r["wh"]],np.float32); left={}
    for w in(1,2):
        n=0; ok=False; a=np.zeros(L); 
        for t in range(L-1,-1,-1):
            s=T[t][w]
            if s["stunned"]:
                if n==0: ok=t+1<L and T[t+1][w]["alive"]
                n+=1; a[t]=n if ok else -1
            else: n=0
        left[w]=a
    was={1:False,2:False}
    for t in range(0,L):
        if T[t][0] is None or len(T[t])<8 or T[t][7] is None: continue
        raw=T[t][7][0]
        if not T[t][1]["alive"]: break
        o=np.clip(np.nan_to_num(adapt_obs_277(raw[None]),posinf=10,neginf=-10),-10,10); fx.update(o,wh,np.ones(1,bool))
        me=int(np.rint(o[0,13])); he=int(np.clip(np.rint(o[0,28]),0,5)); 
        for w,i in((1,me),(2,he)):
            v=left[w][t]; p=fx.stun_left[0,i]
            if v>0:
                err.append((p,v,w)); 
                if not was[w]: first[int(round(p))][int(v)]+=1
            was[w]=v>0
E=np.array(err); d=np.abs(E[:,0]-E[:,1])
for w in(1,2): q=E[:,2]==w; print("me" if w==1 else "he","n",q.sum(),"off by more than 2 ticks %.3f, 4 ticks %.3f, median %.1f"%((d[q]>2).mean(),(d[q]>4).mean(),np.median(d[q])))
print("only the flag: best constant is off by more than 4 ticks in %.3f"%(np.abs(np.median(E[:,1])-E[:,1])>4).mean())
for k,v in sorted(first.items()): print("said at the start",k,"true",v.most_common(7))
