/* Short-sequence Gated DeltaNet. Arrays are [node,16,128] or [node,16].
 * The prompt trie is topologically ordered. Parallelize over heads when
 * innovations are being constructed. Decode rows are independent. */
#include <stdint.h>
#include <math.h>
#include <immintrin.h>

static inline float sum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    r = _mm_add_ps(r, _mm_movehl_ps(r,r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r,r,1)));
}
static inline void dot2(const float *q,const float *k,const float *a,float *dq,float *dk) {
    __m256 v0 = _mm256_setzero_ps(), v1=v0, w0=v0, w1=v0;
    for(int j=0;j<128;j+=16) {
        __m256 x=_mm256_loadu_ps(a+j),y=_mm256_loadu_ps(a+j+8);
        v0=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),x,v0);
        v1=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+8),y,v1);
        w0=_mm256_fmadd_ps(_mm256_loadu_ps(k+j),x,w0);
        w1=_mm256_fmadd_ps(_mm256_loadu_ps(k+j+8),y,w1);
    }
    *dq=sum8(_mm256_add_ps(v0,v1)); *dk=sum8(_mm256_add_ps(w0,w1));
}

void recurrence(const float *q, const float *k, const float *v,
                const float *beta, const float *g,
                const float *kc, const float *uc, const float *gc,
                const int64_t *path, const int64_t *length,
                float *out, float *innovation,
                int n, int width, int prefill, int threads) {
    int outer=prefill ? 16 : n;
    int inner=prefill ? n : 16;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<outer;++i) {
        for(int l=0;l<inner;++l) {
            const int row=prefill?l:i;
            const int head=prefill?i:l;
            const int idx=row*16+head;
            const float *qr=q+idx*128, *kr=k+idx*128;
            float rq[128]={0}, rk[128]={0};
            const int limit=prefill?length[row]:width;
            for(int t=0;t<limit;t++) {
                int p=path[row*width+t];
                if(p<0) continue;
                int h=p*16+head;
                float dq,dk;
                dot2(qr,kr,kc+h*128,&dq,&dk);
                float decay=expf(g[idx]-gc[h]);
                dq*=decay; dk*=decay;
                const float *u=uc+h*128;
                for(int j=0;j<128;++j) {
                    rq[j]+=dq*u[j];
                    rk[j]+=dk*u[j];
                }
            }
            float d,unused;
            dot2(qr,kr,kr,&d,&unused);
            for(int j=0;j<128;++j) {
                int p=idx*128+j;
                float u=beta[idx]*(v[p]-rk[j]);
                innovation[p]=u;
                out[p]=rq[j]+d*u;
            }
        }
    }
}
