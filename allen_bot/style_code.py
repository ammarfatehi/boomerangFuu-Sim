"""D273: the 16 counts of a playstyle (style_file.py) squeezed into K numbers by an autoencoder, in the same file format: the first K places, the rest 0, the last still says "known".
   in a folder with styles.npz and styles_all.npz:   python -m allen_bot.style_code sizes   |   python -m allen_bot.style_code make K   -> codes.npz, codes_all.npz"""
import sys, numpy as np, torch
torch.set_num_threads(2); z=np.load("styles.npz"); v=torch.tensor(z["v"][:,:,:16]); N=len(v)
def fit(X,k,seed=0,steps=700):
    torch.manual_seed(seed); L=torch.nn.Linear; en=torch.nn.Sequential(L(16,32),torch.nn.GELU(),L(32,k)); de=torch.nn.Sequential(L(k,32),torch.nn.GELU(),L(32,16)); o=torch.optim.AdamW([*en.parameters(),*de.parameters()],5e-3,weight_decay=1e-2); F=X.reshape(-1,16)
    for s in range(steps):
        for q in o.param_groups: q["lr"]=5e-3*min(1,2*(1-s/steps))+1e-5
        b=F[torch.randint(len(F),(256,))]; c=en(b); c=c+.1*torch.randn_like(c); l=((de(c)-b)**2).mean()+1e-3*(c**2).mean(); o.zero_grad(); l.backward(); o.step()
    return en.eval(),de.eval()
if sys.argv[1]=="sizes":
    perm=np.random.default_rng(0).permutation(N)
    for k in (1,2,3,4,6,8):
        e=[];p=[]
        for f in range(5):
            te=perm[f::5]; tr=np.setdiff1d(np.arange(N),te); en,de=fit(v[tr],k,f)
            with torch.no_grad(): e.append(((de(en(v[te]))-v[te])**2).mean().item())
            F=v[tr].reshape(-1,16); mu=F.mean(0); U=torch.linalg.svd(F-mu,full_matrices=False)[2][:k]; Y=v[te]-mu; p.append(((Y@U.T@U-Y)**2).mean().item())
        print(k,"left over for unseen bots: autoencoder %.3f  pca %.3f  nothing %.3f"%(np.mean(e),np.mean(p),(v**2).mean()),flush=True)
else:
    k=int(sys.argv[2]); en,de=fit(v,k); 
    with torch.no_grad(): c=en(v); mu,sd=c.mean((0,1)),c.mean(1).std(0)
    for f in ("styles.npz","styles_all.npz"):
        a=np.load(f); x=torch.tensor(a["v"][:,:,:16])
        with torch.no_grad(): c=((en(x)-mu)/sd).clamp(-4,4).numpy()
        V=np.zeros_like(a["v"]); V[:,:,:k]=c; V[:,:,-1]=1; np.savez(f.replace("styles","codes"),v=V,pool=a["pool"],name=a["name"])
        m=c.mean(1); print(f,len(m),"wobble of a draw against the spread:",(c.std(1).mean(0)/m.std(0)).round(2))
    n=[str(s) for s in a["name"]]; print("examples",{s:m[n.index(s)].round(1).tolist() for s in ("Mick","Juker","SA_118","GP_far","main1","Self-play A","Chiraag","Ammar")})
    d=np.sqrt(((m[:,None]-m[None])**2).sum(-1)); C=c.reshape(-1,k); own=np.repeat(np.arange(len(m)),64); near=np.sqrt(((C[:,None]-m[None])**2).sum(-1)).argmin(1); print("a draw is nearest to its own bot: %.0f%%"%(100*(near==own).mean()))
