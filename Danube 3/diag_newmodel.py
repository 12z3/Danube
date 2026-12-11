# -*- coding: utf-8 -*-
"""
Диагностика на НОВИЯ модел (rho_h + екзогенни двигатели) срещу персистентност,
върху реални маловодни дни от архива. Пуска се офлайн, без GloFAS.

    python diag_newmodel.py /път/до/папката/с/PDF-ите
"""
import os, sys
import numpy as np
import datetime as dt

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DanubeM_3.py")


def load():
    src = open(MODEL, encoding="utf-8").read().replace('if __name__ == "__main__":', 'if False:')
    g = {"__file__": MODEL}
    exec(compile(src, MODEL, "exec"), g)
    return g


def persist(a_from, a_to):
    d = float(np.dot(a_from, a_from))
    return float(np.dot(a_to, a_from) / d) if d > 0 else 0.0


def main():
    g = load()
    load_station = g["load_station"]
    try_load_station = g["try_load_station"]
    fit_climatology = g["fit_climatology"]
    clim_predict = g["clim_predict"]
    bfe = g["build_features_exog"]
    ridge = g["_ridge"]
    KMK = g["KM_KOZLODUY"]
    LAM = g["RIDGE_LAMBDA"]
    UPS = g["UPSTREAM_STATIONS"]

    km_L, kota_L, ser_L = load_station("Лом")
    km_O, kota_O, ser_O = load_station("Оряхово")
    wO = (km_L - KMK) / (km_L - km_O); wL = 1 - wO

    upstream = {}
    for name in UPS:
        r = try_load_station(name)
        if r is not None and r[2]:
            upstream[name] = r
    sets = [set(ser_L), set(ser_O)] + [set(r[2]) for r in upstream.values()]
    common = sorted(set.intersection(*sets))
    if len(common) < 400:
        upstream = {}; common = sorted(set(ser_L) & set(ser_O))
    dates = common
    n = len(dates); idx = {d: i for i, d in enumerate(dates)}
    t0 = dates[0]
    E = np.array([wL * (kota_L + ser_L[d] / 100.0) + wO * (kota_O + ser_O[d] / 100.0) for d in dates])
    L = np.array([kota_L + ser_L[d] / 100.0 for d in dates])
    O = np.array([kota_O + ser_O[d] / 100.0 for d in dates])
    beta = fit_climatology(dates, E, t0); clim = clim_predict(dates, beta, t0)
    anom = E - clim
    La = L - clim_predict(dates, fit_climatology(dates, L, t0), t0)
    Oa = O - clim_predict(dates, fit_climatology(dates, O, t0), t0)
    up_anoms = []
    for name, (km_u, kota_u, ser_u) in upstream.items():
        U = np.array([kota_u + ser_u[d] / 100.0 for d in dates])
        up_anoms.append(U - clim_predict(dates, fit_climatology(dates, U, t0), t0))
    gf = None

    print("Ред: %d дни (%s .. %s). Изпреварващи: %s" %
          (n, dates[0], dates[-1], ", ".join(upstream.keys()) or "няма"))
    print("Аномалия: min=%.2f m, max=%.2f m (реален диапазон на маловодие/пълноводие)"
          % (float(anom.min()), float(anom.max())))

    BT = g["BACKTEST_DAYS"]
    split = max(1, n - BT)

    # --- Обучение по хоризонт (НОВИЯ модел) + персистентност за сравнение ---
    rho_h, coef_h = {}, {}
    print("\n h |  НОВ модел RMSE |  Персистентност |  Клим-връщане RMSE | НОВ бие ли перс.?")
    for h in range(1, 15):
        tr = [i for i in range(1, split) if dates[i] + dt.timedelta(days=h) in idx]
        a_i = np.array([anom[i] for i in tr])
        a_ih = np.array([anom[idx[dates[i] + dt.timedelta(days=h)]] for i in tr])
        rb = persist(a_i, a_ih)
        X = np.array([bfe(i, anom, La, Oa, up_anoms, gf) for i in tr])
        cb = ridge(X, a_ih - rb * a_i, LAM)
        e_new, e_pers, e_clim = [], [], []
        for i in range(split, n):
            dd = dates[i] + dt.timedelta(days=h)
            if dd in idx:
                a_hat = rb * anom[i] + np.array(bfe(i, anom, La, Oa, up_anoms, gf)) @ cb
                e_new.append(anom[idx[dd]] - a_hat)
                e_pers.append(anom[idx[dd]] - anom[i])   # персистентност на аномалията
                e_clim.append(anom[idx[dd]] - 0.0)       # връщане към нормата (anom=0)
        rn = np.sqrt(np.mean(np.array(e_new) ** 2)) * 100
        rp = np.sqrt(np.mean(np.array(e_pers) ** 2)) * 100
        rc = np.sqrt(np.mean(np.array(e_clim) ** 2)) * 100
        print("  %2d |     %6.1f см   |     %6.1f см   |      %6.1f см    |   %s"
              % (h, rn, rp, rc, "ДА" if rn <= rp + 0.1 else "НЕ <-- ПРОБЛЕМ"))
        # цял ред за прогнозата
        trf = [i for i in range(1, n) if dates[i] + dt.timedelta(days=h) in idx]
        a_if = np.array([anom[i] for i in trf])
        a_ihf = np.array([anom[idx[dates[i] + dt.timedelta(days=h)]] for i in trf])
        rho_h[h] = persist(a_if, a_ihf)
        Xf = np.array([bfe(i, anom, La, Oa, up_anoms, gf) for i in trf])
        coef_h[h] = ridge(Xf, a_ihf - rho_h[h] * a_if, LAM)

    print("\nПерсистентност на аномалията rho_h (колко остава след h дни):")
    print("   " + "  ".join("H%d=%.3f" % (h, rho_h[h]) for h in (1, 3, 7, 14)))

    # --- Тест върху НАЙ-МАЛОВОДНИЯ ден в тестовия прозорец ---
    cand = [i for i in range(split, n - 14) if all((dates[i] + dt.timedelta(days=k)) in idx for k in range(1, 15))]
    o = min(cand, key=lambda i: anom[i])   # най-дълбока отрицателна аномалия
    print("\nНАЙ-МАЛОВОДЕН тестов ден: %s | кота=%.3f m | аномалия=%.2f m" % (dates[o], E[o], anom[o]))
    # днешни екзогенни признаци в момента o
    feat = np.array(bfe(o, anom, La, Oa, up_anoms, gf))

    def pe(h):
        clim_fut = clim_predict([dates[o] + dt.timedelta(days=h)], beta, t0)[0]
        return clim_fut + rho_h[h] * anom[o] + float(feat @ coef_h[h])

    print("\n  h | Реално (m) | НОВ модел (m) | Δ нов (см) | Персист. (m) | Клим-връщане (m)")
    prevn = E[o]
    for h in range(1, 15):
        real = E[idx[dates[o] + dt.timedelta(days=h)]]
        fn = pe(h)
        clim_fut = clim_predict([dates[o] + dt.timedelta(days=h)], beta, t0)[0]
        pers = E[o]                      # персистентност на котата (плоско)
        climb = clim_fut                 # пълно връщане към нормата
        dcm = (fn - prevn) * 100; prevn = fn
        print("  %2d |  %8.3f  |   %8.3f    |   %+5.1f    |   %8.3f   |    %8.3f"
              % (h, real, fn, dcm, pers, climb))

    # проверка за фалшив скок: колко см се движи прогнозата към нормата за 7 дни?
    move7 = (pe(7) - E[o]) * 100
    gap7 = (clim_predict([dates[o] + dt.timedelta(days=7)], beta, t0)[0] - E[o]) * 100
    print("\nЗа 7 дни: прогнозата се мести %+.1f см; до нормата има %+.1f см." % (move7, gap7))
    print("Ако прогнозата НЕ прескача разликата до нормата - няма фалшив скок.")
    # реагира ли Δ на двигателите (не е ли чиста аритметична прогресия)?
    deltas = [round((pe(h) - (E[o] if h == 1 else pe(h - 1))) * 100, 2) for h in range(1, 15)]
    d2 = np.diff(deltas)
    print("Δ по дни:", deltas)
    print("Вторите разлики на Δ (ако не са константа - Δ НЕ е аритметична прогресия):",
          [round(float(x), 2) for x in d2])


if __name__ == "__main__":
    main()
