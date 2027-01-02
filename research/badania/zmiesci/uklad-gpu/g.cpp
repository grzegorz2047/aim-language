// CPU emulation of the per-lane loads of a projection kernel.
#include <cmath>
#include <cstring>
#include "E:/AIM/work/dev6/aim-work-25.0-dev6.57/tools/qwen4/sycl_kernels/smol_sycl_project43.h"
#include "E:/AIM/work/dev6/aim-work-25.0-dev6.57/tools/qwen4/sycl_common/bf16_layout.h"
using U=uint32_t; using L=uint64_t;
#define X extern "C" __declspec(dllexport)
static size_t fixed_at(L n){return size_t((12*n+127)/128*32);}        // words
// Lane = one output column of one tile. Aligned u32 loads only.
struct Lane{ U bits[8]; };
static inline Lane load(const U*b,L n,L t,U half,U lane){
  const U*d=b+3*t; const U*f=b+fixed_at(n)+176*t; const U*ov=b+fixed_at(n)+176*n+(d[0]&0x3fffffff);
  const U mode=d[0]>>30, s=32*half+lane, g=s/8, j=s%8, base=d[1]&255;
  const U sm[2]={f[64*half+lane],f[64*half+32+lane]};
  L p[8]={}; for(U i=0;i<3;i++) p[i]=f[128+6*g+2*i]|L(f[129+6*g+2*i])<<32;
  Lane o;
  if(mode==2) for(U i=0;i<5;i++) p[3+i]=ov[10*g+2*i]|L(ov[10*g+2*i+1])<<32;
  const L esc=mode==1?p[0]&p[1]&p[2]:0;
  const U rank=(g?(d[1+g/4]>>(8*(g%4)))&255:0)+U(__builtin_popcountll(esc&((L(1)<<(8*j))-1)));
  const U own=U(esc>>(8*j))&255;
  L exc=0;
  if(mode==1){ const U*q=ov+rank/4; const U sh=8*(rank%4);              // three dwords, tail guard needed
    exc=(q[0]|L(q[1])<<32)>>sh; if(sh) exc|=L(q[2])<<(64-sh); }
  for(U r=0;r<8;r++){
    U code=0; for(U i=0;i<8;i++) code|=U(p[i]>>(8*j+r)&1)<<i;
    U e=mode==2?code:base+code;
    if(own>>r&1) e=U(exc>>(8*__builtin_popcount(own&((1u<<r)-1))))&255;
    const U m=(sm[r/4]>>(8*(r%4)))&255;
    o.bits[r]=((m&127)<<16)|((m&128)<<24)|(e<<23);
  }
  return o;
}
X L check(const U*b,U rows,U cols,const uint16_t*w){      // 0 = exact
  L n=L(rows/8)*(cols/64),h=rows/8;
  for(U g=0;g<cols/64;g++)for(U k=0;k<h;k++)for(U a=0;a<2;a++)for(U l=0;l<32;l++){
    Lane v=load(b,n,L(g)*h+k,a,l);
    for(U r=0;r<8;r++){L i=L(8*k+r)*cols+64*g+2*l+a; if(v.bits[r]!=U(w[i])<<16) return i+1;}}
  return 0;}
static inline float asf(U x){float f;std::memcpy(&f,&x,4);return f;}
static bool same(float a,float b){return !std::memcmp(&a,&b,4);}
// dense chain, present Packed<false> loader, proposed loader. Same row order, one accumulator.
X int project(const U*b,const U*aim,U rows,U cols,const uint16_t*w,const float*x){
  L n=L(rows/8)*(cols/64),h=rows/8; int bad=0;
  for(U g=0;g<cols/64;g++)for(U a=0;a<2;a++)for(U l=0;l<32;l++){
    float d=0,p=0,q=0; U c=64*g+2*l+a;
    for(U k=0;k<h;k++){Lane v=load(b,n,L(g)*h+k,a,l);
      project43::Packed<false> z; z.load(aim,aim[k*(cols/64)+g],{l,a,0});
      for(U r=0;r<8;r++){float in=x[8*k+r];
        d=std::fma(in,asf(U(w[L(8*k+r)*cols+c])<<16),d);p=std::fma(in,asf(z.bits(r,a)),p);q=std::fma(in,asf(v.bits[r]),q);}}
    bad+=!same(d,p)||!same(d,q);}
  return bad;}
X int valid(const U*p,size_t bytes,U r,U c,int lit){return aim::bf16::validate(p,bytes,r,c,lit);}
X int geom(U r,U c,L*o){aim::bf16::Layout l;int k=aim::bf16::geometry(r,c,l);o[0]=l.tiles;o[1]=l.descriptor_planes;o[2]=l.minimum_bytes;o[3]=l.literal_bytes;o[4]=l.literal_fits;return k;}
X L diff(const U*p,U rows,U cols,const uint16_t*w){L n=0;for(U r=0;r<rows;r++)for(U c=0;c<cols;c++)n+=aim::bf16::decode(p,cols,r,c)!=w[L(r)*cols+c];return n;}
X int parity(const U*p,size_t bytes,U r,U c,U*out){try{auto v=smol::parity_tiles(p,bytes,r,c);std::memcpy(out,v.data(),bytes);return 0;}catch(...){return 1;}}
X int smolvalid(U h,U w){U one=1;try{smol::validate(smol::high16,&one,size_t(h)*w*2,h,w);return 1;}catch(...){return 0;}}
