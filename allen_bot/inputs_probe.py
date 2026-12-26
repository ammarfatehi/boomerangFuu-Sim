"""Does a candidate input let a small net foresee "I die / I kill within .5 s" better than the inputs we have? Split by round, 5 folds, same net and start.
usage: probe_fit.py probe.npz"""
import sys,numpy as np,torch
from multiprocessing import get_context
def data():
    Z=np.load("probe2.npz"); X,C,W,g,left,win,kill,stun=[Z[k] for k in("X","C","W","g","left","win","kill","stun")]
    first=np.full(int(g.max())+1,10**6); np.minimum.at(first,g.astype(int),left); left=left-first[g.astype(int)]  # decisions before the last one with both alive
    near=X[:,106+14]*20<9; X,C,W,g,left,win,stun=[a[near] for a in(X,C,W,g,left,win,stun)]
    # inputs of a duel: me and world 106, enemy 1, the 4 nearest discs, box, route, recall
    cols=np.r_[0:150,326:326+4*37,770:779,787:792,792:799,807:815]; cols=cols[cols<X.shape[1]]
    B=X[:,cols].copy(); y=np.stack([(left<=15)&(win<.5),(left<=15)&(win>.5)],-1).astype(np.float32)
    # the same in units: every fraction of the map times the map size / 30
    U=X.copy(); s=W/30.0
    P=[(106,1),(108+0,0)]
    pairs=[106]+[106+26+4*i for i in range(3)]+[106+38]
    for k in range(4): o=326+37*k; pairs+=[o]+[o+17+4*i for i in range(3)]+[o+29+6]
    pairs+=[102]
    for p in pairs: U[:,p:p+2]*=s
    U=U[:,cols]
    A={"what the net has":B,"+ can slash, can throw, seconds he has":np.c_[B,C[:,[0,1,2]]],"+ he can slash":np.c_[B,C[:,3]],"+ seconds I have":np.c_[B,C[:,[3,4]]],"+ clear line":np.c_[B,C[:,5]],
       "+ stun clocks, me and him":B,"positions in units, not map share":U,"all of these":np.c_[U,C[:,:6]]}
    z=lambda *k:[c if i in k else np.zeros_like(c) for i,c in enumerate((C[:,0],C[:,1],C[:,2],C[:,3],C[:,4],C[:,5],C[:,9],C[:,10]))]
    f=lambda M,*k:np.concatenate([M,np.stack(z(*k),-1)],-1); r=np.random.default_rng(5).normal(size=(len(B),2)).astype(np.float32); noise=f(B); noise[:,-2:]=r
    old=[13+i for i in range(39)]+[106+26+i for i in range(12)]+[150+37*k+17+i for k in range(4) for i in range(12)]; N=f(B); N[:,old]=0
    A={"what the net has":f(B),"+ two columns of noise (control)":noise,"+ can slash, can throw, seconds he has":f(B,0,1,2),"+ he can slash":f(B,3),"+ seconds I have":f(B,3,4),"+ clear line":f(B,5),"+ stun clocks, me and him":f(B,6,7),"+ all of these":f(B,*range(8)),"+ all but the stun clocks":f(B,*range(6)),"without the older frames":N}
    return A,y,g,Z
def fit(a):
    name,fold,seed,m=a
    torch.set_num_threads(1); A,y,g,_=data(); X=A[name]; ug=np.unique(g); rng=np.random.default_rng(0); f=dict(zip(ug,rng.permutation(len(ug))%5)); f=np.array([f[k] for k in g]); te=f==fold
    mu,sd=X[~te].mean(0),np.maximum(X[~te].std(0),.02); X=torch.from_numpy(np.clip((X-mu)/sd,-8,8).astype(np.float32)); Y=torch.from_numpy(y); tr=torch.from_numpy(np.nonzero(~te)[0]); te=torch.from_numpy(np.nonzero(te)[0])
    va=tr[torch.from_numpy(np.isin(f[tr.numpy()],[(fold+1)%5]))]; tr=tr[torch.from_numpy(~np.isin(f[tr.numpy()],[(fold+1)%5]))]
    torch.manual_seed(seed); n=torch.nn.Sequential(torch.nn.Linear(X.shape[1],128),torch.nn.Tanh(),torch.nn.Linear(128,64),torch.nn.Tanh(),torch.nn.Linear(64,2)); opt=torch.optim.AdamW(n.parameters(),1e-3,weight_decay=1e-2); L=torch.nn.functional.binary_cross_entropy_with_logits
    best=(9,None); G=torch.Generator().manual_seed(seed)
    for ep in range(12):
        for b in tr[torch.randperm(len(tr),generator=G)].split(512): opt.zero_grad(); L(n(X[b]),Y[b]).backward(); opt.step()
        with torch.no_grad(): v=L(n(X[va]),Y[va]).item(); 
        if v<best[0]:
            with torch.no_grad(): best=(v,L(n(X[te]),Y[te],reduction="none").mean(0).numpy())
    return name,fold,seed,best[1]
if __name__=="__main__":
    A,y,g,Z=data(); print("moments",len(y),"rounds",len(np.unique(g)),"I die in .5 s %.3f, I kill %.3f"%tuple(y.mean(0)))
    p=y.mean(0); base=-(p*np.log(p)+(1-p)*np.log(1-p))
    names=list(A); jobs=[(n,f,s,0) for s in (7,8,9) for n in names for f in range(5)]; R={}
    with get_context("spawn").Pool(7) as P:
        for n,f,s,v in P.imap_unordered(fit,jobs): R[n,f]=R.get((n,f),0)+v/3
    b=np.array([R[names[0],f] for f in range(5)])
    print("%-42s explained: death kill | gain over what the net has, 5 parts"%"")
    for n in names:
        v=np.array([R[n,f] for f in range(5)]); d=(b-v)/base*100
        print("%-42s %5.1f%% %5.1f%% | death %+.2f (+-%.2f) kill %+.2f (+-%.2f)"%(n,*(100*(1-v.mean(0)/base)),d[:,0].mean(),d[:,0].std(ddof=1)/5**.5,d[:,1].mean(),d[:,1].std(ddof=1)/5**.5))
