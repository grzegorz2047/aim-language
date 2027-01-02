"""Ile bloków trzeba, żeby dolna jednostronna granica 95% dla ln(C/A) przeszła próg. Symulacja, bez danych z modeli."""
import numpy as np, math
R = np.random.default_rng(1); T = 200_000
def tq(n):  # kwantyl t(0,95; n-1) z symulacji jest za szumny, więc rozwinięcie Cornisha-Fishera
    z, v = 1.6448536, n - 1
    return z + (z**3 + z)/(4*v) + (5*z**5 + 16*z**3 + 3*z)/(96*v**2) + (3*z**7 + 19*z**5 + 17*z**3 - 15*z)/(384*v**3)
def moc(n, sd, true, prog):
    m = R.normal(math.log(true), sd/math.sqrt(n), T); s = sd*np.sqrt(R.chisquare(n-1, T)/(n-1))
    return float(np.mean(m - tq(n)*s/math.sqrt(n) >= math.log(prog)))
def ile(sd, true, prog, cel):
    lo, hi = 4, 8
    while moc(hi, sd, true, prog) < cel:
        hi *= 2
        if hi > 20000: return ">20000"
    while hi - lo > 1:
        k = (lo+hi)//2
        if moc(k, sd, true, prog) >= cel: hi = k
        else: lo = k
    return hi
cel = 0.8**0.25
print("kontrola: odsetek fałszywych zaliczeń przy C/A = 0,99, n = 8:", moc(8, .03, .99, .99))
print("bloków na komórkę, żeby wszystkie 4 przeszły z szansą 80%% (na komórkę %.3f)" % cel)
print("rozrzut bloku | próg 0,99, C/A=1,00 | 0,99, 1,05 | 0,99, 1,20 | próg 0,90, C/A=1,00 | 0,90, 1,05")
for sd in (.005, .01, .02, .05, .10, .25):
    print(f"{sd:>12.1%}", *(f"{ile(sd, t, p, cel)!s:>10}" for t, p in ((1, .99), (1.05, .99), (1.2, .99), (1, .90), (1.05, .90))), sep=" | ")
b = np.log([1.631, 1.676, .946, .981]); print("4 dawne bloki samego jądra, rozrzut ln:", round(b.std(ddof=1), 3))
