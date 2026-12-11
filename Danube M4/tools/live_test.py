import numpy as np, pandas as pd
bg=pd.read_csv("bg_levels.csv",index_col=0,parse_dates=True)
up=pd.read_csv("upstream_daily.csv",index_col=0,parse_dates=True)
lc=pd.read_csv("live_anchor_cache.csv",index_col=0,parse_dates=True).asfreq("D")
ev=pd.read_csv("eval_arhiv_M3_redove.csv",parse_dates=["d"])
ST={"Smederevo":"Smederevo","MoravaLjubicevski":"MoravaLjubicevski","NoviSad":"NoviSad","Bezdan":"Bezdan","SavaSMitrovica":"SavaSMitrovica"}
# мащаб реално време -> обработени дневни средни (застъпване 2024-11..2025-12)
Q={}
for s in ST:
    z=pd.concat([up["QD_"+s],up["Q_"+s]],axis=1).dropna(); r=float((z.iloc[:,0]/z.iloc[:,1]).median())
    Q[s]=up["QD_"+s].combine_first(up["Q_"+s]*r); print("мащаб RT->QD %s %.3f (n=%d)"%(s,r,len(z)))
def feats(E):
    lqin=np.log(Q["Smederevo"]+Q["MoravaLjubicevski"]).reindex(E.index)
    return lqin, pd.DataFrame({"dE1":E.diff(),"dE3":E.diff(3)/3,
        "dNS3":np.log(Q["NoviSad"]).reindex(E.index).diff(3),"dBZ3":np.log(Q["Bezdan"]).reindex(E.index).diff(3),
        "dSV3":np.log(Q["SavaSMitrovica"]).reindex(E.index).diff(3),"dSM3":lqin.diff(3)})
# --- обучение върху историята 2020-2024 ---
Eh=(bg.E*100).asfreq("D"); lq,Fh=feats(Eh)
Z=pd.concat([Eh,lq.shift(2)],axis=1).dropna(); cf=np.polyfit(Z.iloc[:,1],Z.iloc[:,0],2)
rat=lambda x: pd.Series(np.polyval(cf,x),index=x.index)
Fh["gap0"]=rat(lq)-Eh; Fh["gap1"]=rat(lq.shift(1))-Eh
cols=["dE1","dE3","gap0","gap1","dNS3","dBZ3","dSV3","dSM3"]; colsB=["dE1","dE3"]
W={}
for h in range(1,15):
    y=(Eh.shift(-h)-Eh).rename("y"); a=pd.concat([Fh,y],axis=1).dropna()
    for nm,c in (("full",cols),("base",colsB)):
        A=np.c_[np.ones(len(a)),a[c].values]; W[(nm,h)]=(c,np.linalg.lstsq(A,a.y.values,rcond=None)[0])
# --- живо 2026: водомер Козлодуй ---
pairs=lc[["E","koz"]].dropna(); kz=float(np.median(pairs.E-pairs.koz/100))
El=(kz*100+lc.koz).asfreq("D"); lqL,Fl=feats(El)
Fl["gap0"]=rat(lqL)-El; Fl["gap1"]=rat(lqL.shift(1))-El
print("нула Козлодуй %.3f; кота сега %.2f m; диапазон обучение E %.2f..%.2f m"%(kz,El.dropna().iloc[-1]/100,Eh.min()/100,Eh.max()/100))
rows=[]
for _,r in ev.iterrows():
    d,h=r.d,int(r.h); f=Fl.loc[d] if d in Fl.index else None
    out={"d":d,"h":h,"real":r.real,"m3":r.pub}
    for nm in ("full","base"):
        c,w=W[(nm,h)]
        out[nm]=np.nan if f is None or f[c].isna().any() else float(w[0]+np.dot(w[1:],f[c].values))
    rows.append(out)
R=pd.DataFrame(rows).dropna(subset=["full"])
print("\nЖиво 2026 (едни и същи дни), средна абсолютна грешка, см:")
print(" ден   n | без пром. |   M3 | само тренд | нов (отток отгоре)")
for h in range(1,15):
    s=R[R.h==h]
    if len(s)<5: continue
    print(" %3d %3d | %9.1f | %4.1f | %10.1f | %6.1f"%(h,len(s),s.real.abs().mean(),(s.m3-s.real).abs().mean(),(s.base-s.real).abs().mean(),(s.full-s.real).abs().mean()))
R.to_csv("live_rows.csv",index=False)
