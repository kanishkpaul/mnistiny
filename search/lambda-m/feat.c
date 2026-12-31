/* exposes the unmodified interpreter's own features() */
#define main interp_main
#include "../../check/cache/lambda-m/lambda-m.c"
#undef main
void feats(const unsigned char *x, float *o, long n){for(long i=0;i<n;i++)features(x+784*i,o+47*i);}
int pred1(const unsigned char*x,const unsigned char*w){memcpy(image,x,784);return predict(w);}
