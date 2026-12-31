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
typedef struct{int g,x;short b[10];}Node; static Node*P;static int np;static int*H;enum{HS=1<<23,MAXP=3000000};
static int add(const int*b,int g){uint64_t h=1469598103934665603ull;for(int i=0;i<10;i++)h=(h^b[i])*1099511628211ull;h^=h>>29;
  for(uint32_t q=h&(HS-1);;q=(q+1)&(HS-1)){int e=H[q];if(!e){if(np>=MAXP)return 0;P[np].g=g;P[np].x=0;for(int i=0;i<10;i++)P[np].b[i]=b[i];H[q]=++np;return 1;}
    int same=1;for(int i=0;i<10;i++)same&=P[e-1].b[i]==b[i];if(same)return 0;}}
static int nodecmp(const void*a,const void*b){return ((Node*)b)->g-((Node*)a)->g;}
int main(int c,char**v){
  N=atoi(v[2]);rs=atoi(v[3])*0x9E3779B97F4A7C15ull+1;double lim=atof(v[4]);if(getenv("L"))L=atoi(getenv("L"));
  for(int i=0;i<20;i++)rnd();
  int fd=open(v[1],O_RDONLY);T=mmap(0,(size_t)N*I*4,PROT_READ,MAP_SHARED,fd,0);if(T==MAP_FAILED)return 1;
  FILE*f=fopen("work/train.lab","rb");if(fread(lab,1,I,f)!=I)return 1;fclose(f);for(int i=0;i<I;i++)off[lab[i]+1]++;for(int i=0;i<10;i++)off[i+1]+=off[i];
  XA=malloc((size_t)N*(I/64+1)*8);XB=malloc((size_t)N*(I/64+1)*8);
  /* best-first closure over single swaps; keeps every program with at least thr correct */
  int thr=atoi(getenv("THR")),b[10],o;P=malloc(sizeof(Node)*MAXP);H=calloc(HS,4);double t0=now();
  int r0=0;for(int a=5;a+9<c;a+=10){for(int i=0;i<10;i++)b[i]=atoi(v[a+i]);if(!r0++)narrow(b);add(b,acc(b));}
  int best=0,ex=0;
  while(now()-t0<lim){int w=-1;for(int i=0;i<np;i++)if(!P[i].x&&(w<0||P[i].g>P[w].g))w=i;if(w<0)break;
    P[w].x=1;ex++;for(int i=0;i<10;i++)b[i]=P[w].b[i];if(P[w].g>best){best=P[w].g;show("BEST",best,b,now()-t0);}
    int g0=P[w].g;for(int k=0;k<10;k++){int s0=b[k];single(b,k,res,&o);for(int z=0;z<nc[k];z++)if(res[z]>=thr){b[k]=cand[k][z];add(b,res[z]);}b[k]=s0;}
    if(ex%100==0)printf("expanded %d pool %d last %.4f t=%.0f\n",ex,np,100.*g0/I,now()-t0),fflush(stdout);}
  qsort(P,np,sizeof(Node),nodecmp);f=fopen(getenv("OUT"),"w");for(int i=0;i<np&&i<200000;i++){fprintf(f,"%d %d",P[i].g,P[i].x);for(int j=0;j<10;j++)fprintf(f," %d",P[i].b[j]);fprintf(f,"\n");}fclose(f);
  printf("expanded %d pool %d best %.4f t=%.0f\n",ex,np,100.*P[0].g/I,now()-t0);}
