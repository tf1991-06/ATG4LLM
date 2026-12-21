/* Optional CPU fast path for fit.change. No numerical contraction. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
void addstep(const float *w, const float *d, float *z, size_t n) {
    for(size_t i=0;i<n;++i) {
        float v=w[i]+d[i];
        if(v==w[i] && d[i]!=0.0f) v=nextafterf(w[i],copysignf(INFINITY,d[i]));
        z[i]=v;
    }
}
