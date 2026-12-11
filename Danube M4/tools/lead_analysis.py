# Колко изпреварва измереният отток нагоре по реката нивото при Козлодуй.
import os, numpy as np, pandas as pd
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bg = pd.read_csv(os.path.join(B, "data/bg_levels.csv"), index_col=0, parse_dates=True)
up = pd.read_csv(os.path.join(B, "data/upstream/upstream_daily.csv"), index_col=0, parse_dates=True)
df = bg.join(up, how="left")
E = df.E * 100
Qin = df.QD_Smederevo + df.QD_MoravaLjubicevski          # вход в Железни врата (Дунав след Сава и Тиса + Морава)
lq = np.log(Qin)
print("1) Корелация на нивото при Козлодуй E(t) с ln Q(t-L):")
for nm, s in [("Смедерево+Морава", lq), ("Нови Сад", np.log(df.QD_NoviSad)), ("Бездан", np.log(df.QD_Bezdan)), ("Сава", np.log(df.QD_SavaSMitrovica))]:
    print("   %-17s" % nm, " ".join("L%d:%.3f" % (L, pd.concat([E, s.shift(L)], axis=1).dropna().corr().iloc[0, 1]) for L in range(0, 9)))
print("2) Корелация на промяната E(t+1)-E(t) с промяната ln Q(t+1-L)-ln Q(t-L):")
dE = E.diff().shift(-1)
for nm, s in [("Смедерево+Морава", lq), ("Нови Сад", np.log(df.QD_NoviSad)), ("Бездан", np.log(df.QD_Bezdan))]:
    print("   %-17s" % nm, " ".join("L%d:%.2f" % (L, pd.concat([dE, s.diff().shift(L - 1)], axis=1).dropna().corr().iloc[0, 1]) for L in range(0, 9)))
