/* Rank-six full-vocabulary evaluation. Build with
   gcc -O3 -mavx2 -mfma -ffp-contract=off -fopenmp -shared -fPIC pilot.c -lm -o pilot_native.so
   One thread owns a row. Keep a single tile of FP32 logits and FP64
   reference weights. No [candidates,positions,vocab] intermediate. */
#include <immintrin.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#define TILE 512
#define GROUP 96

/* Match the FP32 dot-product order of vocab.c. */
static inline float logits(const float *z, const float *u, const float *p,
                           float s, int64_t V, int width, float *dst, float mx) {
    __m256 av[6];
    for (int t=0; t<6; ++t) av[t]=_mm256_set1_ps(u[t]);
    __m256 high=_mm256_set1_ps(mx), scale=_mm256_set1_ps(s);
    int j=0;
    for (; j+8<=width; j+=8) {
        __m256 v=_mm256_mul_ps(av[0],_mm256_loadu_ps(p+j));
        for (int t=1; t<6; ++t)
            v=_mm256_fmadd_ps(av[t],_mm256_loadu_ps(p+j+t*V),v);
        v=_mm256_mul_ps(scale,_mm256_add_ps(v,_mm256_loadu_ps(z+j)));
        _mm256_store_ps(dst+j,v);
        high=_mm256_max_ps(high,v);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes,high);
    for (int t=0; t<8; ++t) mx=fmaxf(mx,lanes[t]);
    for (; j<width; ++j) {
        float v=u[0]*p[j];
        for (int t=1; t<6; ++t) v=fmaf(u[t],p[j+t*V],v);
        dst[j]=s*(z[j]+v);
        mx=fmaxf(mx,dst[j]);
    }
    return mx;
}

/* exp(x) for x<=0. Nearest-integer ln(2) reduction via split constants
   and degree-13 Taylor polynomial on [-ln2/2, ln2/2]. The truncation
   error on this interval is at most 6e-18. Logits lower than -700
   relative to the online maximum are negligible at FP64 precision. */
static inline __m256d negexp(__m256d x) {
    #define K(a) _mm256_set1_pd(a)
    #define F(a,b,c) _mm256_fmadd_pd(a,b,c)
    x=_mm256_max_pd(x,K(-700.));
    const __m256d shift=K(0x1.8p52);
    __m256d bias=F(x,K(0x1.71547652b82fep+0),shift);
    __m256d n=_mm256_sub_pd(bias,shift);
    __m256i bits=_mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(bias),_mm256_set1_epi64x(1023)),52);
    __m256d r=F(n,K(-0x1.62e42fefa39efp-1),x);
    r=F(n,K(-0x1.abc9e3b39803fp-56),r);
    __m256d rr=_mm256_mul_pd(r,r);
    __m256d even=F(rr,K(1./479001600.),K(1./3628800.));
    __m256d odd=F(rr,K(1./6227020800.),K(1./39916800.));
    even=F(rr,even,K(1./40320.));
    odd=F(rr,odd,K(1./362880.));
    even=F(rr,even,K(1./720.));
    odd=F(rr,odd,K(1./5040.));
    even=F(rr,even,K(1./24.));
    odd=F(rr,odd,K(1./120.));
    even=F(rr,even,K(1./2.));
    odd=F(rr,odd,K(1./6.));
    even=F(rr,even,K(1.));
    odd=F(rr,odd,K(1.));
    return _mm256_mul_pd(F(odd,r,even),_mm256_castsi256_pd(bits));
    #undef F
    #undef K
}

static inline double sum4(__m256d v) {
    __m128d u=_mm_add_pd(_mm256_castpd256_pd128(v),_mm256_extractf128_pd(v,1));
    return _mm_cvtsd_f64(_mm_add_sd(u,_mm_unpackhi_pd(u,u)));
}

static inline double eval_tile(const float *x, const float *ref, double *w, int width,
                               double mx, int is_ref, int is_kl, double *dif) {
    __m256d sum=_mm256_setzero_pd(), d=sum, m=_mm256_set1_pd(mx);
    int i=0;
    for (; i+4<=width; i+=4) {
        __m256d xx=_mm256_cvtps_pd(_mm_load_ps(x+i));
        __m256d u=negexp(_mm256_sub_pd(xx,m));
        sum=_mm256_add_pd(sum,u);
        if (is_kl) {
            if (is_ref) {
                _mm256_store_pd(w+i,u);
            } else {
                __m256d b=_mm256_cvtps_pd(_mm_load_ps(ref+i));
                d=_mm256_fmadd_pd(_mm256_load_pd(w+i),_mm256_sub_pd(xx,b),d);
            }
        }
    }
    *dif=sum4(d);
    double part=sum4(sum);
    for (; i<width; ++i) {
        double u=exp((double)x[i]-mx);
        part+=u;
        if (is_kl) {
            if (is_ref) w[i]=u;
            else *dif+=w[i]*((double)x[i]-ref[i]);
        }
    }
    return part;
}

void eval_pilot6(const float *restrict z, const float *restrict v, const float *restrict p,
                 const float *restrict s, const int64_t *restrict y, double *restrict out,
                 int64_t K, int64_t N, int64_t V, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t row=0; row<N; ++row) {
        const int64_t target=y[row];
        const float *raw=z+row*V;
        float ref[TILE] __attribute__((aligned(64)));
        float tmp[TILE] __attribute__((aligned(64)));
        double w[TILE] __attribute__((aligned(64)));
        for (int64_t off=0; off==0 || off+1<K; off+=GROUP) {
            /* Include reference zero in every group. */
            const int count=(K-off<=GROUP+1)?(int)(K-off):GROUP+1;
            float high[GROUP+1], gold[GROUP+1]={0};
            double denom[GROUP+1]={0}, moment[GROUP+1]={0};
            for (int c=0; c<count; ++c) high[c]=-FLT_MAX;
            for (int64_t j=0; j<V; j+=TILE) {
                const int width=(V-j<TILE)?(int)(V-j):TILE;
                double ref_rescale=1;
                for (int c=0; c<count; ++c) {
                    const int64_t id=(c==0 ? 0 : off+c)*N+row;
                    float *x=c==0 ? ref : tmp;
                    float mx=logits(raw+j, v+6*id, p+j, s[id], V, width, x, high[c]);
                    double rescale=mx>high[c] && j>0 ? exp((double)high[c]-mx) : 1.;
                    if (target>=j && target<j+width) gold[c]=x[target-j];
                    double dif;
                    double part=eval_tile(x, ref, w, width, mx, c==0, target<0, &dif);
                    if (target<0) {
                        if (c==0) ref_rescale=rescale;
                        else moment[c]=moment[c]*ref_rescale+dif;
                    }
                    denom[c]=denom[c]*rescale+part;
                    high[c]=mx;
                }
            }
            if (off==0) out[row]=target<0 ? 0. : log(denom[0])+((double)high[0]-gold[0]);
            for (int c=1; c<count; ++c) {
                const int64_t id=(off+c)*N+row;
                if (target>=0) {
                    out[id]=log(denom[c])+((double)high[c]-gold[c]);
                } else {
                    /* KL = log(Z_k/Z_ref) - E_ref[logit_k - logit_ref].
                       Use FP64 throughout both terms to preserve small KL. */
                    double ratio=(denom[c]-denom[0])/denom[0];
                    double d=log1p(ratio)+(((double)high[c]-high[0])-moment[c]/denom[0]);
                    out[id]=d<0. && d>-1e-12 ? 0. : d;
                }
            }
        }
    }
}
