import math,json
SLOP=0.005; PR=0.01; R=0.877800047; DT=0.016666
def load_proxies(scene):
    m=json.load(open(f'recorder/maps/{scene}.json')); out=[]
    for i,o in enumerate(m['obstacles']):
        if o.get('is_trigger') or o.get('is_moving') or o['layer']!='Obstacle': continue
        if o['shape']=='box': out.append(dict(i=i,name=o['name'],kind='box',v=[tuple(c) for c in o['corners']],r=PR))
        elif o['shape']=='polygon':
            for pth in o['paths']: out.append(dict(i=i,name=o['name'],kind='polygon',v=[tuple(c) for c in pth],r=PR))
        elif o['shape']=='circle': out.append(dict(i=i,name=o['name'],kind='circle',v=[(o['cx'],o['cy'])],r=o.get('r',o.get('radius'))))
    for s in out:
        xs=[p[0] for p in s['v']]; ys=[p[1] for p in s['v']]; s['bb']=(min(xs)-s['r'],min(ys)-s['r'],max(xs)+s['r'],max(ys)+s['r'])
    return out
def closest(P,s):
    """core distance from point P to convex poly / point; returns dist, closest pt, feature indices tuple"""
    v=s['v']; n=len(v)
    if n==1: return math.hypot(P[0]-v[0][0],P[1]-v[0][1]), v[0], (0,)
    best=None; inside=True; sign=None
    for j in range(n):
        a=v[j]; b=v[(j+1)%n]; ex,ey=b[0]-a[0],b[1]-a[1]
        cr=ex*(P[1]-a[1])-ey*(P[0]-a[0])
        if sign is None: sign=s.get('orient')
        tt=((P[0]-a[0])*ex+(P[1]-a[1])*ey)/(ex*ex+ey*ey)
        if tt<=0: q=a; f=(j,)
        elif tt>=1: q=b; f=((j+1)%n,)
        else: q=(a[0]+ex*tt,a[1]+ey*tt); f=(j,(j+1)%n)
        d=math.hypot(P[0]-q[0],P[1]-q[1])
        if best is None or d<best[0]: best=(d,q,f)
    # inside test
    if 'orient' not in s:
        s['orient']=1 if sum(v[j][0]*v[(j+1)%n][1]-v[(j+1)%n][0]*v[j][1] for j in range(n))>0 else -1
    ins=all(s['orient']*((v[(j+1)%n][0]-v[j][0])*(P[1]-v[j][1])-(v[(j+1)%n][1]-v[j][1])*(P[0]-v[j][0]))>=0 for j in range(n))
    if ins: return 0.0,P,best[2]
    return best
def toi(P,d,rA,s,tmax=1.0):
    """point proxy A radius rA translating P -> P+d ; static proxy s. returns state,t"""
    total=rA+s['r']; target=max(SLOP,total-3*SLOP); tol=0.25*SLOP
    t1=0.0; it=0; v=s['v']
    def pos(t): return (P[0]+d[0]*t,P[1]+d[1]*t)
    while True:
        A=pos(t1); dist,q,f=closest(A,s)
        if dist<=0: return 'overlapped',0.0
        if dist<target+tol: return 'touching',t1
        if len(f)==1:
            ax=((q[0]-A[0])/dist,(q[1]-A[1])/dist); typ='pts'
            def findmin(t,ax=ax):
                X=pos(t); k=max(range(len(v)),key=lambda j:-(v[j][0]*ax[0]+v[j][1]*ax[1]))
                return (v[k][0]-X[0])*ax[0]+(v[k][1]-X[1])*ax[1],k
            def ev(k,t,ax=ax):
                X=pos(t); return (v[k][0]-X[0])*ax[0]+(v[k][1]-X[1])*ax[1]
        else:
            b1=v[f[0]]; b2=v[f[1]]; ex,ey=b2[0]-b1[0],b2[1]-b1[1]; L=math.hypot(ex,ey); nx,ny=ey/L,-ex/L
            mid=((b1[0]+b2[0])/2,(b1[1]+b2[1])/2)
            if (A[0]-mid[0])*nx+(A[1]-mid[1])*ny<0: nx,ny=-nx,-ny
            def findmin(t,nx=nx,ny=ny,mid=mid):
                X=pos(t); return (X[0]-mid[0])*nx+(X[1]-mid[1])*ny,0
            def ev(k,t,nx=nx,ny=ny,mid=mid):
                X=pos(t); return (X[0]-mid[0])*nx+(X[1]-mid[1])*ny
        done=False; t2=tmax; pb=0
        while True:
            s2,k=findmin(t2)
            if s2>target+tol: return 'separated',tmax
            if s2>target-tol: t1=t2; break
            s1=ev(k,t1)
            if s1<target-tol: return 'failed',t1
            if s1<=target+tol: return 'touching',t1
            a1,a2=t1,t2; rc=0
            while True:
                if rc&1: t=a1+(target-s1)*(a2-a1)/(s2-s1)
                else: t=0.5*(a1+a2)
                rc+=1
                sv=ev(k,t)
                if abs(sv-target)<tol: t2=t; break
                if sv>target: a1=t; s1=sv
                else: a2=t; s2=sv
                if rc==50: break
            pb+=1
            if pb==8: break
        it+=1
        if it==20: return 'failed',t1
def cast(P,dirv,dist,rA,shapes,opts):
    """returns (frac_dist, normal, shape) nearest hit or None"""
    if dist<=0: return None
    d=(dirv[0]*dist,dirv[1]*dist); best=None
    x0,x1=min(P[0],P[0]+d[0])-rA-0.05,max(P[0],P[0]+d[0])+rA+0.05; y0,y1=min(P[1],P[1]+d[1])-rA-0.05,max(P[1],P[1]+d[1])+rA+0.05
    for s in shapes:
        bb=s['bb']
        if bb[2]<x0 or bb[0]>x1 or bb[3]<y0 or bb[1]>y1: continue
        st,t=toi(P,d,rA,s)
        hit = st=='touching' or (st=='failed' and opts.get('failed_hits'))
        if hit and t==0 and opts.get('ignore_t0'): hit=False
        if hit:
            C=(P[0]+d[0]*t,P[1]+d[1]*t); dd,q,f=closest(C,s)
            n=((C[0]-q[0])/dd,(C[1]-q[1])/dd) if dd>1e-12 else (0,0)
            if best is None or t<best[0]: best=(t,n,s,C,st)
    return best
def collide(P,mv,shapes,opts,depth=0,trace=None):
    depth+=1
    sp=math.hypot(*mv)
    if sp<=0: return mv,None
    dirv=(mv[0]/sp,mv[1]/sp)
    h=cast(P,dirv,sp*DT,R,shapes,opts)
    if h is None: return mv,None
    t,n,s,C,st=h
    if trace is not None: trace.append((depth,round(t,4),n,s['name'],st))
    if depth<2:
        dot=mv[0]*n[0]+mv[1]*n[1]
        m2=(mv[0]-n[0]*dot-dirv[0]*0.01,mv[1]-n[1]*dot-dirv[1]*0.01)
        out,_=collide(P,m2,shapes,opts,depth,trace)
        return out,out
    return (0.0,0.0),(0.0,0.0)
def squish(P,shapes,opts,depth=0,trace=None):
    if depth>5: return P
    for s in shapes:
        bb=s['bb']
        if P[0]<bb[0]-R or P[0]>bb[2]+R or P[1]<bb[1]-R or P[1]>bb[3]+R: continue
        dd,q,f=closest(P,s)
        if dd<=0: continue
        if dd-(R-0.01)-s['r']<0:           # OverlapCircle(R-0.01)
            pen=R+s['r']-dd                 # Distance(physicsCollider) incl radii
            n=((P[0]-q[0])/dd,(P[1]-q[1])/dd)
            v4=(n[0]*pen,n[1]*pen)
            h=cast(P,n,pen,R-0.01,shapes,opts)
            if h is not None:
                hn=h[1]; dot=v4[0]*hn[0]+v4[1]*hn[1]; v5=(v4[0]-hn[0]*dot,v4[1]-hn[1]*dot)
            else: v5=v4
            if trace is not None: trace.append(('sq',depth,s['name'],round(pen,5),h is not None))
            return squish((P[0]+v5[0],P[1]+v5[1]),shapes,opts,depth+1,trace)
    return P
def move_actor(P,v,shapes,opts,trace=None):
    P2=squish(P,shapes,opts,0,trace)
    sp=math.hypot(*v)
    if sp>40: v=(v[0]*40/sp,v[1]*40/sp)
    mv,vel=collide(P2,v,shapes,opts,0,trace)
    v1=vel if vel is not None else v
    return (P2[0]+mv[0]*DT,P2[1]+mv[1]*DT),v1
