#define AIM_COLUMN60_PORTABLE
#define AIM_GROUP61_HOST_TEST
#include "E:/AIM/work/dev6/aim-work-25.0-dev6.60/tools/qwen4/sycl_common/bf16_column60.h"
#include "E:/AIM/work/dev6/aim-work-25.0-dev6.61/tools/qwen4/sycl_common/bf16_group61.h"
#include <cstdio>
#include <vector>
#include <cstdlib>
using U=uint32_t; using V=std::vector<U>;
static V rd(const char*f){FILE*h=fopen(f,"rb");if(!h){puts("brak");exit(2);}fseek(h,0,2);long n=ftell(h);rewind(h);V v(n/4);fread(v.data(),4,n/4,h);fclose(h);return v;}
int main(int c,char**a){ // dense I J rows cols
 V d=rd(a[1]),i=rd(a[2]),j=rd(a[3]);U R=atoi(a[4]),C=atoi(a[5]);auto*D=(const uint16_t*)d.data();
 bool vi=aim::indexed::validate(i.data(),i.size()*4,R,C),vj=aim::indexed::validate(j.data(),j.size()*4,R,C);
 size_t ej=0,eg=0,swap=0,lit=0;
 for(U f=0;f<R;f+=8)for(U tc=0;tc<C/64;tc++){U t=f/8*(C/64)+tc;
  for(U k=0;k<64;k++){aim::column60::Column b(j.data(),t,k),w(i.data(),t,k);for(U r=0;r<8;r++){auto z=D[size_t(f+r)*C+64*tc+k];ej+=b.word(r)!=z;swap+=w.word(r)!=z;}}
  const U*w=i.data();U ctl=w[2*t+1];const U*p=w+w[2*t]/4;bool L=ctl==aim::indexed::detail::literal;lit+=L;
  for(U h=0;h<2;h++){U ab[16],pc[16];for(U l=0;l<16;l++){U g=2*(l%8)+h;ab[l]=L?0:p[128+16*(l/8)+g];pc[l]=!L&&l<8?p[160+g]:0;}
   for(U r=0;r<8;r++)for(U l=0;l<16;l++){U g=2*r+h;U q=L?p[g*16+l]:aim::group61::detail::compact_pair(p,ctl,g,l,ab[r],ab[r+8],pc[r]);
    U col=64*tc+32*h+2*l;eg+=(q&65535)!=D[size_t(f+r)*C+col];eg+=(q>>16)!=D[size_t(f+r)*C+col+1];}}}
 printf("%s wag %zu literalne %zu validate I/J %d%d bledy J %zu G %zu | I czytane jak J: %zu\n",a[1],size_t(R)*C,lit,vi,vj,ej,eg,swap);}
