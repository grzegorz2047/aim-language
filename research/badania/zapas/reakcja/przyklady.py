"""Male uklady do testow reakcji (bus #2946). S = zrodlo, K = pozniejszy kandydat. Wynik: przewaga logitu, wieksza lepsza.
I = [f(-S,K)-f(-S,0)] - [f(S,K)-f(S,0)]   przyrost efektu ablacji
R = f(-S,K(-S)) - f(-S,K(S))              wartosc reakcji (K(S) = zapis z czystego przebiegu)
P = [f(-S,K(S))-f(-S,0)] - [f(S,K(S))-f(S,0)]   czesc bierna, zapis K ten sam w obu tlach
Tozsamosc: I = R + P."""
import numpy as np
n=lambda x:x/np.sqrt((x*x).mean()+1e-12)
def cztery(x0,s,k,f,zamroz=False):
    """k(x, skala) zwraca zapis kandydata; zamroz: skala wejscia z czystego przebiegu."""
    sc=lambda x:1/np.sqrt((x*x).mean()+1e-12)
    a,b=x0+s,x0; z=sc(a); kS,kB=k(a*z),k(b*(z if zamroz else sc(b)))
    I=(f(b+kB)-f(b))-(f(a+kS)-f(a)); R=f(b+kB)-f(b+kS); P=(f(b+kS)-f(b))-(f(a+kS)-f(a))
    assert abs(I-R-P)<1e-9*(1+abs(I)); return tuple(round(float(v),3) for v in (I,R,P))
e=np.eye(6); lin=lambda x:x[0]; post=lambda x:4*n(x)[0]; nat=lambda x:-np.logaddexp(0,-x[0])
print('            uklad                                        I      R      P')
def w(t,r): print(f'{t:50s}',*(f'{v:7.3f}' for v in r))
# 1. K nie czyta zrodla wcale, S pisze duzo w innym kierunku. Reaguje sama normalizacja.
k1=lambda y:2*max(0,y[1])*e[0]; x=1.0*e[1]+e[2]; s=3*e[0]
w('1 slepy K, zwykla skala, wynik liniowy',cztery(x,s,k1,lin)); w('1 slepy K, skala zamrozona',cztery(x,s,k1,lin,True))
# 2. prawdziwy zapas: pisze, gdy brak znaku S
k2=lambda y:3*max(0,1-4*max(0,y[3]))*e[0]; s=3*e[0]+2*e[3]
w('2 czynny zapas, skala zamrozona',cztery(x,s,k2,lin,True))
# 3. bierne: K pisze zawsze tyle samo
k3=lambda y:3*e[0]
w('3 staly K, wynik liniowy',cztery(x,3*e[0],k3,lin)); w('3 staly K, wynik po normalizacji',cztery(x,3*e[0],k3,post)); w('3 staly K, wynik w natach',cztery(x,3*e[0],k3,nat))
# 4. S hamuje K: po wylaczeniu S kandydat przestaje szkodzic. R>0, a zapasu nie ma.
k4=lambda y:-3*min(1,max(0,y[3]))*e[0]
w('4 K szkodzil z powodu S, skala zamrozona',cztery(x,1*e[0]+2*e[3],k4,lin,True))
# 5. dwa zapasy, odczyt nasycony: blokada jednego nic nie zmienia
g=lambda *k:min(3,sum(k)); print('5 dwa czynne zapasy, nasycenie: R jednego',g(3,3)-g(0,3),' R drugiego',g(3,3)-g(3,0),' R obu naraz',g(3,3)-g(0,0))
# 6. podmiana srednia zostawia znak 'zrobione'
m=.8*(3*e[0]+2*e[3]); z=1/np.sqrt(((x+s)**2).mean())
print('6 zapis zapasu z (2): czysty %.2f, po wylaczeniu zerem %.2f, po podmianie srednia %.2f'%(k2((x+s)*z)[0],k2(x*z)[0],k2((x+m)*z)[0]))
