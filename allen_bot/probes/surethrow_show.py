import pickle,glob,numpy as np
from collections import Counter
D=[pickle.load(open(f,'rb')) for f in glob.glob('/tmp/st_*.pkl')]; gaps=[2,3,4,5,6,8,10,12]
def j(i,k): return sum((d[i].get(k,[]) for d in D),[])
print('distance'.ljust(46),' '.join(f'{g:5d}' for g in gaps),len(j(0,('throw, tap',6))),'spots')
for w in ('throw, tap','throw, half charge','throw, full charge','dash in + slash','slash'):
    f=lambda x,p='%4.0f%%': p%(100*np.mean(x)) if len(x) else '    -'
    print(f'{w}: he stands still'.ljust(46),' '.join(f(j(0,(w,g))) for g in gaps)); print('   seconds until he is dead'.ljust(46),' '.join('%5.2f'%np.median(j(1,(w,g))) if j(1,(w,g)) else '    -' for g in gaps))
    for cd in (0,1):
        for r in (0,3,6,9,12,18):
            y=sum((d[3].get((w,cd,r),Counter()) for d in D),Counter()); print(f"   nothing saves him, dash {'cooling' if cd else 'ready  '}, reacts {r/60:.2f} s".ljust(46),' '.join(f(j(2,(w,cd,r,g))) for g in gaps),' first way out:',dict(y))
