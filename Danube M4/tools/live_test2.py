import numpy as np, pandas as pd
exec(open("live_test.py").read().split("# --- обучение")[0])
def build(E, cf=None):
    lq,F=feats(E)
    F["dSM1"]=lq.diff(1); F["dSM2"]=lq.diff(2)
    F["dNS1"]=np.log(Q["NoviSad"]).reindex(E.index).diff(1)
    if cf is not None:
        g=pd.Series(np.polyval(cf,lq),index=E.index)-E
        F["gapA"]=g-g.rolling(10,min_periods=5).median().shift(1)   # дисбаланс спрямо собственото ниво от последните 10 дни
        g1=pd.Series(np.polyval(cf,lq.shift(1)),index=E.index)-E
        F["gapA1"]=g1-g1.rolling(10,min_periods=5).median().shift(1)
    return lq,F
Eh=(bg.E*100).asfreq("D"); lq,_=feats(Eh)
Z=pd.concat([Eh,lq.shift(2)],axis=1).dropna(); Z=Z[Z.index.year<=2023]; cf=np.polyfit(Z.iloc[:,1],Z.iloc[:,0],2)
_,Fh=build(Eh,cf)
pairs=lc[["E","koz"]].dropna(); kz=float(np.median(pairs.E-pairs.koz/100))
El=(kz*100+lc.koz).asfreq("D"); _,Fl=build(El,cf)
V={"тренд":["dE1","dE3"],
   "промени отток":["dE1","dE3","dSM1","dSM2","dSM3","dNS1","dNS3","dBZ3","dSV3"],
   "промени+дисбаланс":["dE1","dE3","dSM1","dSM2","dSM3","dNS1","dNS3","dBZ3","dSV3","gapA","gapA1"]}
res={}
for h in range(1,15):
    y=(Eh.shift(-h)-Eh).rename("y")
    for nm,c in V.items():
        a=pd.concat([Fh[c],y],axis=1).dropna(); tr=a[a.index.year<=2023]; te=a[a.index.year==2024]
        A=lambda X: np.c_[np.ones(len(X)),X[c].values]
        w=np.linalg.lstsq(A(tr),tr.y.values,rcond=None)[0]; res[("hist",nm,h)]=np.abs(te.y.values-A(te)@w).mean()
        w2=np.linalg.lstsq(A(a),a.y.values,rcond=None)[0]   # за живия тест: обучение на цялата история 2020-2024
        yl=(El.shift(-h)-El).rename("y"); b=pd.concat([Fl[c],yl],axis=1).dropna()
        b=b[b.index.isin(ev[ev.h==h].d)]
        res[("live",nm,h)]=(np.abs(b.y.values-A(b)@w2).mean(), len(b))
print("ИСТОРИЯ (тест 2024) | ЖИВО 2026 (същите дни като M3)")
print(" ден | тренд  отток  +дисб. ||  n   без   M3   тренд  отток  +дисб.")
for h in range(1,15):
    s=ev[(ev.h==h)]
    l=[res[("live",nm,h)] for nm in V]
    sub=s[s.d.isin(pd.concat([Fl[V['промени+дисбаланс']],(El.shift(-h)-El).rename('y')],axis=1).dropna().index)]
    print(" %3d | %5.1f %6.1f %6.1f || %3d %5.1f %5.1f %6.1f %6.1f %6.1f"%(h,res[("hist","тренд",h)],res[("hist","промени отток",h)],res[("hist","промени+дисбаланс",h)],
          l[2][1],sub.real.abs().mean(),(sub.pub-sub.real).abs().mean(),l[0][0],l[1][0],l[2][0]))
