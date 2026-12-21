/* gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -fPIC -shared threshold.c -lm -o threshold_native.so
 * Find each interval of float32 gains in [0,2] giving the target as the first
 * maximizer. Float32 inputs are promoted for the slope and intersection math.
 */
#include <stdint.h>
#include <math.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
static inline double dot6(const float *a, const float *p, int64_t V) {
    double r = (double)a[0]*p[0];
    for (int i=1;i<6;i++) r += (double)a[i]*p[i*V];
    return r;
}

/* Intersect with b + t*m >= 0. If the competitor occurs first, use > 0. */
static inline void update(double b, double m, int strict, float *lo, float *hi) {
    if (m==0.0) {
        if (b<0 || (strict && b==0.0)) *lo=3.0f;
        return;
    }
    if (m>0) {
        if (b>0) return;
        double t=-b/m;
        float f=(float)t;
        if (f<t || (strict && f==t)) f=nextafterf(f,INFINITY);
        if (*lo<f) *lo=f;
    } else {
        if (b+2*m>0) return;
        double t=-b/m;
        float f=(float)t;
        if (f>t || (strict && f==t)) f=nextafterf(f,-INFINITY);
        if (*hi>f) *hi=f;
    }
}
void intervals6(const float *z, const float *a, const float *p, const int64_t *target,
                float *lo, float *hi, int64_t C, int64_t N, int64_t V, int threads) {
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for (int64_t row=0;row<N;row++) {
        const float *s=z+row*V;
        int64_t y=target[row];
        double zy=s[y];
        for (int64_t c=0;c<C;c++){
            int64_t k=c*N+row;
            const float *ac=a+6*k;
            double dy=dot6(ac,p+y,V);
            float L=0.0f, H=2.0f;
            int64_t j=0;
#ifdef __AVX2__
            /* An affine margin strictly positive at both endpoints requires
             * no bound. Check four vocabulary entries simultaneously. */
            __m256d av[6];
            for (int l=0;l<6;l++) av[l]=_mm256_set1_pd(ac[l]);
            __m256d ys=_mm256_set1_pd(zy), yd=_mm256_set1_pd(dy);
            __m256d zero=_mm256_setzero_pd();
            for (;j+4<=V && L<=H;j+=4) {
                __m256d d=_mm256_mul_pd(av[0],_mm256_cvtps_pd(_mm_loadu_ps(p+j)));
                for (int l=1;l<6;l++)
                    d=_mm256_add_pd(d,_mm256_mul_pd(av[l],_mm256_cvtps_pd(_mm_loadu_ps(p+j+l*V))));
                __m256d b=_mm256_sub_pd(ys,_mm256_cvtps_pd(_mm_loadu_ps(s+j)));
                __m256d m=_mm256_sub_pd(yd,d);
                __m256d end=_mm256_add_pd(b,_mm256_add_pd(m,m));
                int mask=_mm256_movemask_pd(_mm256_cmp_pd(_mm256_min_pd(b,end),zero,_CMP_LE_OQ));
                if(mask) {
                    double bs[4],ms[4];
                    _mm256_storeu_pd(bs,b);
                    _mm256_storeu_pd(ms,m);
                    while(mask && L<=H) {
                        int q=__builtin_ctz((unsigned)mask);
                        mask&=mask-1;
                        if(j+q!=y) update(bs[q],ms[q],j+q<y,&L,&H);
                    }
                }
            }
#endif
            for (;j<V && L<=H;j++)
                if (j!=y) update(zy-s[j],dy-dot6(ac,p+j,V),j<y,&L,&H);
            lo[k]=L<=H?L:3.0f;
            hi[k]=L<=H?H:-1.0f;
        }
    }
}
