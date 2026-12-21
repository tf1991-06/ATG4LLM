/* gcc -O3 -mavx2 -mfma -ffast-math -fopenmp -shared -fPIC vocab.c -lm -o vocab_native.so
 * Rank-six affine updates, scaled logits, first argmax, and exact full-vocabulary NLL.
 * Process conditions together for cache reuse, without forming a C*N*V tensor.
 */
#include <immintrin.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <limits.h>
#define TILE 4096
#define CC 12

void eval6(const float *restrict z, const float *restrict a, const float *restrict p,
           const float *restrict scales, const int64_t *restrict target,
           int64_t *restrict top, float *restrict nll,
           int64_t C, int64_t N, int64_t V, int threads) {
    int64_t groups=(C+CC-1)/CC;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t r=0;r<groups*N;r++) {
        const int64_t row=r/groups;
        const int64_t c0=(r%groups)*CC;
        const int num=(C-c0<CC)?(int)(C-c0):CC;
        float scratch[TILE] __attribute__((aligned(64)));
        float best[CC], gold[CC];
        double running[CC];
        int win[CC];
        for (int c=0;c<num;c++) {
            best[c]=-FLT_MAX;
            gold[c]=0;
            win[c]=0;
            running[c]=0;
        }
        const float *base=z+row*V;
        for (int64_t j=0;j<V;j+=TILE) {
            int width=(V-j<TILE)?(int)(V-j):TILE;
            for (int c=0;c<num;c++) {
                const int64_t k=(c0+c)*N+row;
                const float *u=a+k*6;
                const float scale=scales[k];
                float mx=best[c];
                int id=win[c];
                int i=0;
                __m256 av[6];
                for(int l=0;l<6;l++) av[l]=_mm256_set1_ps(u[l]);
                __m256 sv=_mm256_set1_ps(scale), high=_mm256_set1_ps(mx);
                __m256i ids=_mm256_set1_epi32(id);
                __m256i lane=_mm256_setr_epi32(0,1,2,3,4,5,6,7);
                for (;i+8<=width;i+=8) {
                    const float *q=p+j+i;
                    __m256 val=_mm256_mul_ps(av[0],_mm256_loadu_ps(q));
                    for(int l=1;l<6;l++)
                        val=_mm256_fmadd_ps(av[l],_mm256_loadu_ps(q+l*V),val);
                    val=_mm256_mul_ps(sv,_mm256_add_ps(val,_mm256_loadu_ps(base+j+i)));
                    _mm256_store_ps(scratch+i,val);
                    __m256 larger=_mm256_cmp_ps(val,high,_CMP_GT_OQ);
                    ids=_mm256_blendv_epi8(ids,_mm256_add_epi32(_mm256_set1_epi32((int)(j+i)),lane),_mm256_castps_si256(larger));
                    high=_mm256_max_ps(high,val);
                }
                float sums[8];int ix[8];
                _mm256_storeu_ps(sums,high);_mm256_storeu_si256((__m256i*)ix,ids);
                for(int lane_id=0;lane_id<8;lane_id++) {
                    if(sums[lane_id]>mx || (sums[lane_id]==mx && ix[lane_id]<id)) {
                        mx=sums[lane_id];id=ix[lane_id];
                    }
                }
                for (;i<width;i++) {
                    const float *q=p+j+i;
                    float val=u[0]*q[0];
                    for(int l=1;l<6;l++) val=fmaf(u[l],q[l*V],val);
                    float s=scale*(base[j+i]+val);
                    scratch[i]=s;
                    if(s>mx){mx=s;id=(int)(j+i);}
                }
                if (target[row]>=j && target[row]<j+width) gold[c]=scratch[target[row]-j];
                double part=0;
                #pragma omp simd reduction(+:part)
                for (int i=0;i<width;i++) part+=(double)expf(scratch[i]-mx);
                if(mx>best[c] && j!=0) running[c]*=exp((double)best[c]-mx);
                running[c]+=part;
                best[c]=mx;win[c]=id;
            }
        }
        for(int c=0;c<num;c++) {
            const int64_t k=(c0+c)*N+row;
            top[k]=(int64_t)win[c];
            nll[k]=(float)(log(running[c])+((double)best[c]-gold[c]));
        }
    }
}
