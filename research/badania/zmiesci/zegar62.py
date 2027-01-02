import ctypes as c,time,os,random
k=c.WinDLL('kernel32'); n=os.cpu_count()
def t():
    v=[c.c_uint64() for _ in range(3)]; k.GetSystemTimes(*map(c.byref,v)); return v[1].value+v[2].value
p=[]; e=time.perf_counter()+35
while time.perf_counter()<e:
    a=time.perf_counter_ns(); x=t(); b=time.perf_counter_ns(); p.append(((a+b)/2,x)); time.sleep(.02+random.random()*.03)
for w in(.9,1.4):
    d=[]
    for i,(a,x) in enumerate(p):
        for b,y in p[i+1:]:
            if b-a>=w*1e9: d.append(((y-x)*100/n-(b-a))/1e6); break
    d.sort(); m=len(d); print('okno',w,'s, probek',m,'roznica ms min',round(d[0],1),'1%',round(d[m//100],1),'mediana',round(d[m//2],1),'99%',round(d[-m//100],1),'max',round(d[-1],1),'poza 31,25 ms:',sum(abs(z)>31.25 for z in d))
