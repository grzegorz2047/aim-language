"""Przeliczenie planu E5 z #2719. Tylko symulacja, bez danych z modeli."""
import numpy as np, math
R = np.random.default_rng(20270101); T = 100_000
def q(p, v):  # kwantyl t, dokładnie przez bisekcję całki
    f = lambda x: math.exp(math.lgamma((v+1)/2)-math.lgamma(v/2))/math.sqrt(v*math.pi)*(1+x*x/v)**(-(v+1)/2)
    lo, hi = 0., 60.
    for _ in range(60):
        m = (lo+hi)/2; xs = np.linspace(0, m, 2001); ys = np.array([f(x) for x in xs])
        c = .5 + (xs[1]/3)*(ys[0]+ys[-1]+4*ys[1:-1:2].sum()+2*ys[2:-1:2].sum())
        lo, hi = (m, hi) if c < p else (lo, m)
    return lo
def seria(n, sd, true):  # wspólny wynik 4 komórek: zaliczone, niezaliczone, nierozstrzygnięte
    m = R.normal(math.log(true), sd/math.sqrt(n), (T, 4)); e = sd*np.sqrt(R.chisquare(n-1, (T, 4))/(n-1))/math.sqrt(n)
    ok = (m - q(.95, n-1)*e >= math.log(.99)).all(1); bad = (m + q(.9875, n-1)*e < math.log(.99)).any(1)
    return ok.mean(), (bad & ~ok).mean()
print("t 0,95 dla 11 stopni", round(q(.95, 11), 4), "(tablice 1,7959)")
print("\n1. tabela N z planu przy C/A=1,00"); [print(n, s, "%.3f" % seria(n, s, 1.)[0]) for n, s in ((12, .0098), (24, .0144), (36, .0179), (48, .0208))]
print("\n2. budżet: dopuszczone N, gdy 1,25*pilot*3N/32 <= 60 min (bez rezerwy profilowania)")
for n in (12, 24, 36, 48): print(n, "pilot najwyżej", round(60/(1.25*3*n/32), 1), "min")
print("szacunek pilota z planu 27-68 min, bez startów")
print("\n3. szansa przejścia pilota, 8 bloków, próg 1,6*max(s) ; 4 komórki i osobno A/A oraz C/C = 8 wartości s")
print("prawdziwy rozrzut | do N=12 | do N=48")
for sd in (.002, .004, .005, .006, .01, .013, .02, .05):
    s = 1.6*sd*np.sqrt(R.chisquare(7, (T, 8))/7).max(1); print(f"{sd:.1%}", "%.3f" % (s <= .0098).mean(), "%.3f" % (s <= .0208).mean(), sep=" | ")
print("\n4. seria N=12 bez pilota: zaliczone / niezaliczone / nierozstrzygnięte")
tr = (.90, .95, 1., 1.05, 1.10, 1.20); print("rozrzut", *tr, sep=" | ")
for sd in (.01, .02, .05, .10, .25):
    o = []
    for t in tr:
        a, b = seria(12, sd, t); o.append(f"{a:.0%}/{b:.0%}/{1-a-b:.0%}")
    print(f"{sd:.0%}", *o, sep=" | ")
print("\n5. stan maszyny zmienia C/A między blokami (±g), szum własny 0,3%: co widzi pilot i jaki jest prawdziwy rozrzut")
for g in (.02, .05, .25):
    z = R.choice((-g, g), (T//10, 8)); aa = R.normal(0, .003, (T//10, 8)); ca = z + R.normal(0, .003, (T//10, 8))
    print(f"±{g:.0%}", "s(A/A) mediana %.2f%%" % (100*np.median(aa.std(1, ddof=1))), "s(C/A) mediana %.2f%%" % (100*np.median(ca.std(1, ddof=1))))
