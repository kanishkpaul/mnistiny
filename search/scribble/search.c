/* joint stroke search on 0/1 train errors. usage: search table N seed seconds [init ids...]
   single-coordinate exact descent, exact pair moves (branch and bound), random restarts/perturbations */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <fcntl.h>
#include <sys/mman.h>
#define I 60000
static const float*T; static int N, off[11]; static uint8_t lab[I];
static uint64_t rs; static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return rs>>20;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define TC(c) (T+(size_t)(c)*I)
static int acc(const int*b){int g=0;for(int k=0;k<10;k++)for(int i=off[k];i<off[k+1];i++){float t=TC(b[k])[i];int ok=1;for(int j=0;j<10;j++)ok&=(j==k)|(TC(b[j])[i]<t);g+=ok;}return g;}
static float M[I];
static void maxexcept(const int*b,int a,int c){ /* rival max among fixed classes other than a,c and other than the true label */
  for(int i=0;i<I;i++)M[i]=-1e30f;
  for(int j=0;j<10;j++)if(j!=a&&j!=c){const float*t=TC(b[j]);for(int i=0;i<off[j];i++)M[i]=t[i]>M[i]?t[i]:M[i];for(int i=off[j+1];i<I;i++)M[i]=t[i]>M[i]?t[i]:M[i];}
}
static uint64_t *XA,*XB; static int L=300; static int cand[10][8192],nc[10];
static int single(const int*b,int k,int*res,int*out){int bg=-1; /* res[c]=accuracy with class k = c */
  static float t[I];maxexcept(b,k,-1);
  for(int j=0;j<10;j++)if(j!=k)for(int i=off[j];i<off[j+1];i++){float v=TC(b[j])[i];if(v>M[i])t[i]=v;else t[i]=-1e30f;}
  int bi=b[k];
  for(int z=0;z<nc[k];z++){int c=cand[k][z];const float*q=TC(c);int g=0;
    for(int i=0;i<off[k];i++)g+=q[i]<t[i];for(int i=off[k+1];i<I;i++)g+=q[i]<t[i];for(int i=off[k];i<off[k+1];i++)g+=q[i]>M[i];
    res[z]=g;if(g>bg||(c==bi&&g>=bg))bg=g,bi=c;}
  *out=bg;
  return bi;}
typedef struct{int u,c;}UC; static int cmp(const void*a,const void*b){return ((UC*)b)->u-((UC*)a)->u;}
static int pairs(int*b,int p,int q,int cur){ /* exact best pair for classes p,q; returns new accuracy */
  static float t[I];static int ix[I];maxexcept(b,p,q);int m=0;
  for(int j=0;j<10;j++)if(j!=p&&j!=q)for(int i=off[j];i<off[j+1];i++){float v=TC(b[j])[i];if(v>M[i]){t[m]=v;ix[m++]=i;}}
  int W=(m+63)/64;static UC A[8192],B[8192];static int own[2][8192];
  int np=off[p+1]-off[p],nq=off[q+1]-off[q];
  for(int s=0;s<2;s++){int k=s?q:p;uint64_t*X=s?XB:XA;UC*U=s?B:A;
    for(int q=0;q<nc[k];q++){int c=cand[k][q];const float*z=TC(c);uint64_t*x=X+(size_t)c*W;int g=0;
      for(int w=0;w<W;w++){uint64_t v=0;int e=m-w*64<64?m-w*64:64;for(int r=0;r<e;r++)v|=(uint64_t)(z[ix[w*64+r]]<t[w*64+r])<<r;x[w]=v;g+=__builtin_popcountll(v);}
      int o=0;for(int i=off[k];i<off[k+1];i++)o+=z[i]>M[i];own[s][c]=o;U[q].u=g+o;U[q].c=c;}
    qsort(U,nc[k],sizeof(UC),cmp);}
  int best=cur,bp=b[p],bq=b[q];
  /* bound: total <= U_A(c) + own_B(d) and <= U_B(d) + own_A(c) */
  for(int a=0;a<nc[p];a++){int c=A[a].c;if(A[a].u+nq<=best)break;const uint64_t*x=XA+(size_t)c*W;const float*zc=TC(c);
    for(int e=0;e<nc[q];e++){int d=B[e].c;if(B[e].u+own[0][c]<=best){if(B[e].u+np<=best)break;continue;}
      if(A[a].u+own[1][d]<=best)continue;
      const uint64_t*y=XB+(size_t)d*W;int g=own[0][c]+own[1][d];for(int w=0;w<W;w++)g+=__builtin_popcountll(x[w]&y[w]);
      if(g<=best)continue;
      const float*zd=TC(d);g-=own[0][c]+own[1][d];
      for(int i=off[p];i<off[p+1];i++)g+=(zc[i]>M[i])&(zc[i]>zd[i]);
      for(int i=off[q];i<off[q+1];i++)g+=(zd[i]>M[i])&(zd[i]>zc[i]);
      if(g>best){best=g;bp=c;bq=d;}}}
  b[p]=bp;b[q]=bq;return best;}
static void show(const char*s,int g,const int*b,double t){printf("%s %.4f",s,100.*g/I);for(int i=0;i<10;i++)printf(" %d",b[i]);printf("  t=%.0f\n",t);fflush(stdout);}
static int res[8192];static UC U[8192];
static void full(void){for(int k=0;k<10;k++){nc[k]=N;for(int i=0;i<N;i++)cand[k][i]=i;}}
static void narrow(const int*b){int o;full();for(int k=0;k<10;k++){single(b,k,res,&o);for(int i=0;i<N;i++)U[i].u=res[i],U[i].c=i;qsort(U,N,sizeof(UC),cmp);
  for(int i=0;i<L;i++)cand[k][i]=U[i].c;nc[k]=L;int h=0;for(int i=0;i<L;i++)h|=cand[k][i]==b[k];if(!h)cand[k][L-1]=b[k];}}
static int descend(int*b){int g=acc(b),stale=0,o,last=-1;while(stale<10)for(int s=0,k=rnd()%10;s<10&&stale<10;s++,k=(k+3)%10){if(k==last){stale++;continue;}int n=single(b,k,res,&o);if(o>g){g=o;b[k]=n;stale=0;}else stale++;last=k;}return g;}
static int polish(int*b,int g){int pr[45],n=0;for(int i=0;i<10;i++)for(int j=0;j<i;j++)pr[n++]=i*10+j;for(int i=44;i>0;i--){int j=rnd()%(i+1),z=pr[i];pr[i]=pr[j];pr[j]=z;}
  for(int s=0,i=0;s<45;i=(i+1)%45){int h=pairs(b,pr[i]/10,pr[i]%10,g);if(h>g){g=h;s=0;}else s++;}return g;}
int main(int c,char**v){
  N=atoi(v[2]);rs=atoi(v[3])*0x9E3779B97F4A7C15ull+1;double lim=atof(v[4]);if(getenv("L"))L=atoi(getenv("L"));int margin=getenv("G")?atoi(getenv("G")):25;
  for(int i=0;i<20;i++)rnd();
  int fd=open(v[1],O_RDONLY);T=mmap(0,(size_t)N*I*4,PROT_READ,MAP_SHARED,fd,0);if(T==MAP_FAILED)return 1;
  FILE*f=fopen("work/train.lab","rb");if(fread(lab,1,I,f)!=I)return 1;fclose(f);for(int i=0;i<I;i++)off[lab[i]+1]++;for(int i=0;i<10;i++)off[i+1]+=off[i];
  XA=malloc((size_t)N*(I/64+1)*8);XB=malloc((size_t)N*(I/64+1)*8);
  int b[10],best[10],cur[10],gb=0,gc=0;double t0=now();int have=c>=15;
  if(have){for(int i=0;i<10;i++)b[i]=atoi(v[5+i]);full();gc=descend(b);}
  else{ /* several random starts on full lists, keep the best */
    for(int r=0;r<6;r++){int a[10];for(int i=0;i<10;i++)a[i]=rnd()%N;full();int g=descend(a);show("start",g,a,now()-t0);if(g>gc){gc=g;memcpy(b,a,sizeof b);}}}
  show("descent",gc,b,now()-t0);narrow(b);gc=polish(b,gc);show("polish",gc,b,now()-t0);
  memcpy(cur,b,sizeof b);memcpy(best,b,sizeof b);gb=gc;int since=0;
  for(int it=1;now()-t0<lim;it++){
    memcpy(b,cur,sizeof b);int r=2+rnd()%4;while(r--){int k=rnd()%10;b[k]=cand[k][rnd()%(rnd()%2?30:nc[k])];}
    int g=descend(b);if(g>=gc-margin)g=polish(b,g);
    if(g>gc||(g>gc-(int)(rnd()%10)&&g<gc)){gc=g;memcpy(cur,b,sizeof b);}
    if(g>gb){gb=g;memcpy(best,b,sizeof b);show("BEST",g,b,now()-t0);if(acc(b)!=g)printf("MISMATCH\n");narrow(b);since=0;}
    else if(++since%60==0){memcpy(cur,best,sizeof cur);gc=gb;}
    if(it%50==0)printf("it %d cur %.4f t=%.0f\n",it,100.*gc/I,now()-t0),fflush(stdout);
  }
  full();int g=descend(best);show("FINAL",g,best,now()-t0);}
