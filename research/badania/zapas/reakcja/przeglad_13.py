import sys; sys.path.insert(0,sys.argv[1]); from netdbg import conditional as c
def t(e,tol=.2,harm=.5,**r):
    x=dict(id='x',f00=1.,f01=1.,f10=1.,f11=1.,freeze=1.,fixed10=1.,fixed_freeze=1.); x.update(r); x.update(replay00=x['f00'],replay10=x['f10'],fixed00=x['f00'])
    y=c.from_rows([x],replay_mode='exact',replay_tol=0,effect_tol=tol,read_error=e,min_fixed_ratio=.5,max_fixed_ratio=2,max_harm_share=harm)['texts'][0]; return y['pattern'],y['reaction_resolution'],y['uncertain_fields']
print('1 F=.205',t(.01,f10=1.1,fixed10=1.205),'| prawda F=.185',t(0,f10=1.1,fixed10=1.185)[0])
print('2 CoAx=.21',t(.01,f11=.79),'| prawda .17',t(0,f00=1.01,f01=.99,f10=.99,f11=.80,freeze=.99)[0])
print('3 R=F=.199995 e=1e-5',t(1e-5,f10=1.199995,fixed10=1.199995),'| prawda R=F=.200015',t(0,f10=1.200015,fixed10=1.200015)[0])
print('4 R=.019 F=.05 bez progu',t(.01,None,f10=1.019,fixed10=1.05)[0],'| prog 0',t(.01,0,f10=1.019,fixed10=1.05)[0])
for F in(.21,.23): print('5 bez max_harm_share F',F,t(.01,.2,None,f00=2.,f10=2.,f01=2.,fixed10=1+F)[0])
