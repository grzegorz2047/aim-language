G=2**30;M=2**20
V,W,F,H,KVH,D,L=151936,2560,9728,32,8,128,36
S=dict(norm=W,q=H*D,k=KVH*D,v=KVH*D,qr=H*D,kr=KVH*D,att=H*D,o=W,residual=W,post=W,gate=F,up=F,sig=F,silu=F,prod=F,down=W,next=W,hidden=W)
s=sum(S.values()); print('stage floats/row',s,'KiB',s*4/1024)
sm=dict(norm=576,q=576,k=192,v=192,qr=576,kr=192,att=576,o=576,residual=576,post=576,gate=1536,up=1536,sig=1536,silu=1536,prod=1536,down=576,next=576,hidden=576); print('smol check',sum(sm.values()))
T=8192; lim=T+1
fixed=dict(decode_stages=L*s*4,rope=lim*D*4,logits=V*4,raw=H*lim*4,response=H*lim*4,kv_extra_row=2*KVH*D*4*L,jobs=L*(2*F+W+H*D+2*KVH*D+W)//64*24)
for k,v in fixed.items(): print(k,round(v/M,3),'MiB')
f=sum(fixed.values()); print('fixed',f/M,'MiB',f/G,'GiB')
for B in (8,32,64,128,199,256,512,1024,2048,8192):
    rows=B*s*4
    resp=B*H*lim*4
    keysB=B*KVH*D*4; keysT=T*KVH*D*4
    # as written: scratch=capacity*(192+9*limit): keys per batch rows
    asw=rows+B*(KVH*D+H*lim)*4+B*4
    chunk=rows+resp+keysT
    print(B,'rows',round(rows/M,1),'scores',round(resp/M,1),'as-written',round((asw+f)/G,3),'GiB; chunked with full key copy',round((chunk+f)/G,3),'GiB; no key copy',round((rows+resp+f)/G,3))
for name,w in (('raw',7.492430686950684),('proj',5.88585),('all',5.71344)):
    print(name,'slack @9.005',round(9534655610/G+.125-w-2.25,3),'@8.880',round(9534655610/G-w-2.25,3))
print('SLM decode partials',((lim+3)//4)*16*4,'softmax weights',lim*4+1024+4096,'prefill partials at n=8192',(T+3)//4*16*4)
print('raw+FP16 KV+.3',7.49243+1.125+.3,' raw, FP32 KV 4096',7.49243+1.125+.3)
print('one arena proj GiB',5.88585-0.7245)
print('single gate/up FMA per layer (8192 prompt)',T*W*2*F/1e9,'G; prompt total TFMA',T*(3633315840)/1e12)
# embedding: other arenas
print('24bit embedding planes literal',(320*V//64)*8,2**24)
