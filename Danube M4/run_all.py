# -*- coding: utf-8 -*-
"""
Една команда за дневната прогноза:  python3 run_all.py

1. Пуска DanubeM_3.py в неговата папка ("Danube 3") и сам отговаря "n" на въпроса
   "Инфо за модела искаш ли?". M3 не е променян.
2. Ако M3 завърши успешно, пуска DanubeM4_v1.py (в тази папка).
3. Архивира нивата от чуждестранния участък на ИАППД (arhiv_chuzhdestranen.py).
4. След това пуска DanubeM4_v2.py (валеж ECMWF и воден баланс за дни 7-14).
5. Обновява дневника на разликите (dnevnik_razliki.py): sluzhebni/razliki_prognozi.csv и sluzhebni/problemi.txt.
6. Накрая пуска надзорника DanubeM5.py (в сянка, не е официалната прогноза): смес от моделите по режим.
Ако M3 спре с грешка, M4v1 не се пуска, защото няма днешна прогноза на M3, от която да тръгне.
"""
import os, sys, subprocess, datetime as dt

BASE = os.path.dirname(os.path.abspath(__file__))
D3 = os.path.join(os.path.dirname(BASE), "Danube 3")
PY = sys.executable


def run(title, script, cwd, answer=None, args=()):
    print("\n" + "=" * 78 + "\n %s - %s\n" % (title, dt.datetime.now().strftime("%d.%m.%Y %H:%M:%S")) + "=" * 78, flush=True)
    r = subprocess.run([PY, script, *args], cwd=cwd, input=answer, text=True)
    return r.returncode


def main():
    rc = run("1/6  DanubeM_3", os.path.join(D3, "DanubeM_3.py"), D3, answer="n\n", args=("--no-info",))
    if rc != 0:
        print("\n [СТОП] DanubeM_3 завърши с грешка (код %d). DanubeM4_v1 не е пуснат." % rc)
        sys.exit(rc)
    rc = run("2/6  DanubeM4_v1", os.path.join(BASE, "DanubeM4_v1.py"), BASE)
    if rc != 0:
        print("\n [ВНИМАНИЕ] DanubeM4_v1 завърши с грешка (код %d)." % rc)
    # архивът е преди M4v2, за да може кандидатът по Калафат да ползва днешния Калафат
    rc4 = run("3/6  Чуждестранен участък (архив)", os.path.join(BASE, "arhiv_chuzhdestranen.py"), BASE)
    if rc4 != 0:
        print("\n [ВНИМАНИЕ] Архивът на чуждестранния участък не се обнови (код %d). Прогнозите не са засегнати." % rc4)
    rc2 = run("4/6  DanubeM4_v2", os.path.join(BASE, "DanubeM4_v2.py"), BASE)
    rc3 = run("5/6  Дневник на разликите", os.path.join(BASE, "dnevnik_razliki.py"), BASE)
    if rc3 != 0:
        print("\n [ВНИМАНИЕ] Дневникът на разликите не се обнови (код %d). Прогнозите не са засегнати." % rc3)
    else:
        rc5 = run("6/6  DanubeM5 (Надзорник, в сянка)", os.path.join(BASE, "DanubeM5.py"), BASE)
        if rc5 != 0:
            print("\n [ВНИМАНИЕ] DanubeM5 завърши с грешка (код %d). Официалните прогнози не са засегнати." % rc5)
    print("\n Готово." if rc == 0 and rc2 == 0 else "\n [ВНИМАНИЕ] DanubeM4_v2 завърши с грешка (код %d)." % rc2)
    sys.exit(rc or rc2)


if __name__ == "__main__":
    main()
