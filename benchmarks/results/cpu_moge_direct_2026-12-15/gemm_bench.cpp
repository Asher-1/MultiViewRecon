#include <immintrin.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>

static inline float hsum(__m256 x) {
    __m128 l = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    l = _mm_add_ps(l, _mm_movehl_ps(l, l));
    l = _mm_add_ss(l, _mm_movehdup_ps(l));
    return _mm_cvtss_f32(l);
}

template <int RM, int RN>
static inline void bloc43(const float* __restrict A, int64_t lda,
                          const float* __restrict B, int64_t ldb,
                          float* __restrict C, int64_t ldc,
                          int64_t ii, int64_t jj, int64_t k) {
    __m256 c[RN][RM];
    for (int j = 0; j < RN; ++j)
        for (int i = 0; i < RM; ++i) c[j][i] = _mm256_setzero_ps();
    for (int64_t l = 0; l + 8 <= k; l += 8) {
        __m256 bv[RN];
        for (int j = 0; j < RN; ++j) bv[j] = _mm256_loadu_ps(B + ldb*(jj+j) + l);
        for (int i = 0; i < RM; ++i) {
            __m256 av = _mm256_loadu_ps(A + lda*(ii+i) + l);
            for (int j = 0; j < RN; ++j)
                c[j][i] = _mm256_fmadd_ps(av, bv[j], c[j][i]);
        }
    }
    for (int j = 0; j < RN; ++j)
        for (int i = 0; i < RM; ++i)
            C[ldc*(jj+j) + (ii+i)] = hsum(c[j][i]);
}

// Explicit 4x3: 3 B vectors + 12 accumulators + 1 A = 16 regs exactly.
static inline void bloc_exp43(const float* __restrict A, int64_t lda,
                              const float* __restrict B, int64_t ldb,
                              float* __restrict C, int64_t ldc,
                              int64_t ii, int64_t jj, int64_t k) {
    __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps(), c02=_mm256_setzero_ps(), c03=_mm256_setzero_ps();
    __m256 c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps(), c12=_mm256_setzero_ps(), c13=_mm256_setzero_ps();
    __m256 c20=_mm256_setzero_ps(), c21=_mm256_setzero_ps(), c22=_mm256_setzero_ps(), c23=_mm256_setzero_ps();
    const float* a0 = A + lda*(ii+0); const float* a1 = A + lda*(ii+1);
    const float* a2 = A + lda*(ii+2); const float* a3 = A + lda*(ii+3);
    const float* b0 = B + ldb*(jj+0); const float* b1 = B + ldb*(jj+1); const float* b2 = B + ldb*(jj+2);
    for (int64_t l = 0; l + 8 <= k; l += 8) {
        const __m256 B0 = _mm256_loadu_ps(b0 + l);
        const __m256 B1 = _mm256_loadu_ps(b1 + l);
        const __m256 B2 = _mm256_loadu_ps(b2 + l);
        __m256 av = _mm256_loadu_ps(a0 + l);
        c00 = _mm256_fmadd_ps(av, B0, c00); c10 = _mm256_fmadd_ps(av, B1, c10); c20 = _mm256_fmadd_ps(av, B2, c20);
        av = _mm256_loadu_ps(a1 + l);
        c01 = _mm256_fmadd_ps(av, B0, c01); c11 = _mm256_fmadd_ps(av, B1, c11); c21 = _mm256_fmadd_ps(av, B2, c21);
        av = _mm256_loadu_ps(a2 + l);
        c02 = _mm256_fmadd_ps(av, B0, c02); c12 = _mm256_fmadd_ps(av, B1, c12); c22 = _mm256_fmadd_ps(av, B2, c22);
        av = _mm256_loadu_ps(a3 + l);
        c03 = _mm256_fmadd_ps(av, B0, c03); c13 = _mm256_fmadd_ps(av, B1, c13); c23 = _mm256_fmadd_ps(av, B2, c23);
    }
    C[ldc*(jj+0)+(ii+0)]=hsum(c00); C[ldc*(jj+0)+(ii+1)]=hsum(c01); C[ldc*(jj+0)+(ii+2)]=hsum(c02); C[ldc*(jj+0)+(ii+3)]=hsum(c03);
    C[ldc*(jj+1)+(ii+0)]=hsum(c10); C[ldc*(jj+1)+(ii+1)]=hsum(c11); C[ldc*(jj+1)+(ii+2)]=hsum(c12); C[ldc*(jj+1)+(ii+3)]=hsum(c13);
    C[ldc*(jj+2)+(ii+0)]=hsum(c20); C[ldc*(jj+2)+(ii+1)]=hsum(c21); C[ldc*(jj+2)+(ii+2)]=hsum(c22); C[ldc*(jj+2)+(ii+3)]=hsum(c23);
}

// Explicit 6x2: 2 B vectors + 12 acc + 1 A = 15 regs.
static inline void bloc_exp62(const float* __restrict A, int64_t lda,
                              const float* __restrict B, int64_t ldb,
                              float* __restrict C, int64_t ldc,
                              int64_t ii, int64_t jj, int64_t k) {
    __m256 c00=_mm256_setzero_ps(), c01=_mm256_setzero_ps(), c02=_mm256_setzero_ps(), c03=_mm256_setzero_ps(), c04=_mm256_setzero_ps(), c05=_mm256_setzero_ps();
    __m256 c10=_mm256_setzero_ps(), c11=_mm256_setzero_ps(), c12=_mm256_setzero_ps(), c13=_mm256_setzero_ps(), c14=_mm256_setzero_ps(), c15=_mm256_setzero_ps();
    const float* b0 = B + ldb*(jj+0); const float* b1 = B + ldb*(jj+1);
    for (int64_t l = 0; l + 8 <= k; l += 8) {
        const __m256 B0 = _mm256_loadu_ps(b0 + l);
        const __m256 B1 = _mm256_loadu_ps(b1 + l);
        __m256 av = _mm256_loadu_ps(A + lda*(ii+0) + l); c00=_mm256_fmadd_ps(av,B0,c00); c10=_mm256_fmadd_ps(av,B1,c10);
        av = _mm256_loadu_ps(A + lda*(ii+1) + l); c01=_mm256_fmadd_ps(av,B0,c01); c11=_mm256_fmadd_ps(av,B1,c11);
        av = _mm256_loadu_ps(A + lda*(ii+2) + l); c02=_mm256_fmadd_ps(av,B0,c02); c12=_mm256_fmadd_ps(av,B1,c12);
        av = _mm256_loadu_ps(A + lda*(ii+3) + l); c03=_mm256_fmadd_ps(av,B0,c03); c13=_mm256_fmadd_ps(av,B1,c13);
        av = _mm256_loadu_ps(A + lda*(ii+4) + l); c04=_mm256_fmadd_ps(av,B0,c04); c14=_mm256_fmadd_ps(av,B1,c14);
        av = _mm256_loadu_ps(A + lda*(ii+5) + l); c05=_mm256_fmadd_ps(av,B0,c05); c15=_mm256_fmadd_ps(av,B1,c15);
    }
    C[ldc*(jj+0)+(ii+0)]=hsum(c00); C[ldc*(jj+0)+(ii+1)]=hsum(c01); C[ldc*(jj+0)+(ii+2)]=hsum(c02); C[ldc*(jj+0)+(ii+3)]=hsum(c03); C[ldc*(jj+0)+(ii+4)]=hsum(c04); C[ldc*(jj+0)+(ii+5)]=hsum(c05);
    C[ldc*(jj+1)+(ii+0)]=hsum(c10); C[ldc*(jj+1)+(ii+1)]=hsum(c11); C[ldc*(jj+1)+(ii+2)]=hsum(c12); C[ldc*(jj+1)+(ii+3)]=hsum(c13); C[ldc*(jj+1)+(ii+4)]=hsum(c14); C[ldc*(jj+1)+(ii+5)]=hsum(c15);
}

template <int RM, int RN, typename F>
static void run(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C,
                int64_t m, int64_t n, int64_t k, F fn, int64_t BM, int64_t BN) {
    int64_t ytiles = m / (RM * BM);
    int64_t njt = n / RN;
    int64_t njt_b = (njt + BN - 1) / BN;
    int64_t jobs = ytiles * njt_b;
    #pragma omp parallel for schedule(dynamic,1)
    for (int64_t job = 0; job < jobs; ++job) {
        int64_t it = job % ytiles;
        int64_t jb = job / ytiles;
        int64_t j0 = jb * BN;
        int64_t j1 = std::min<int64_t>(njt, j0 + BN);
        int64_t ii = it * RM * BM;
        for (int64_t bi = 0; bi < BM; ++bi)
            for (int64_t jj = j0; jj < j1; ++jj)
                fn(A.data(), k, B.data(), k, C.data(), m, ii + bi*RM, jj*RN, k);
    }
}

int main() {
    struct Shape { int64_t m, n, k; const char* name; };
    Shape shapes[] = {{1024,1370,1024,"1024x1370x1024"},{4096,1370,1024,"4096x1370x1024"},{1024,1370,4096,"1024x1370x4096"}};
    omp_set_num_threads(32);
    for (auto& sh : shapes) {
        int64_t m=sh.m,n=sh.n,k=sh.k;
        std::vector<float> A(m*k), B(n*k), C(n*m);
        for (size_t i=0;i<A.size();++i) A[i]=float((i*2654435761u)&1023)/1024.0f;
        for (size_t i=0;i<B.size();++i) B[i]=float((i*40503u)&1023)/1024.0f;
        auto bench = [&](const char* nm, auto fn, int64_t RM, int64_t RN, int64_t BM, int64_t BN) {
            fn(A,B,C,m,n,k,BM,BN); // warmup via run lambda below
        };
        auto do_bench = [&](const char* nm, auto kern, int64_t RM, int64_t RN, int64_t BM, int64_t BN) {
            auto run_once = [&]() { run<4,3>(A,B,C,m,n,k,[&](const float*Ap,int64_t lda,const float*Bp,int64_t ldb,float*Cp,int64_t ldc,int64_t ii,int64_t jj,int64_t kk){ kern(Ap,lda,Bp,ldb,Cp,ldc,ii,jj,kk); }, BM, BN); };
            // note run template RM hardcoded 4 * BM; adjust ytiles computed inside using template RM param -> need proper
        };
        // Simpler direct runner for each variant with matching RM template
        auto timeit = [&](const char* nm, auto runner) {
            runner(); runner();
            double best=1e9;
            for (int r=0;r<5;++r){ double t0=omp_get_wtime(); runner(); double dt=(omp_get_wtime()-t0)*1e3; best=std::min(best,dt); }
            double gf = 2.0*m*n*k/(best/1e3)/1e9;
            printf("%-12s %-16s %8.2f ms %8.1f GF/s\n", sh.name, nm, best, gf);
        };
        // Dynamically pick BM to have enough jobs: use BM=4 for exp43 (ytiles=m/(4*BM)=64 for m1024), BN=24
        // Use direct job loops with BM*RM handled inside runner.
        #define DEF_RUN(NAME, KERN, RM, RN, BM, BN) \
        { \
            int64_t ytiles = m / ((RM)*(BM)); \
            int64_t njt = n / (RN); \
            int64_t njb = (njt + (BN) - 1)/(BN); \
            int64_t jobs = ytiles * njb; \
            auto runner = [&]() { \
                _Pragma("omp parallel for schedule(dynamic,1)") \
                for (int64_t job=0; job<jobs; ++job) { \
                    int64_t it = job % ytiles; int64_t jb = job / ytiles; \
                    int64_t j0 = jb*(BN); int64_t j1 = std::min<int64_t>(njt, j0+(BN)); \
                    int64_t ii = it*(RM)*(BM); \
                    for (int64_t bi=0; bi<(BM); ++bi) \
                        for (int64_t jj=j0; jj<j1; ++jj) \
                            KERN(A.data(), k, B.data(), k, C.data(), m, ii+bi*(RM), jj*(RN), k); \
                } \
            }; \
            timeit(NAME, runner); \
        }
        DEF_RUN("exp43 BM4 BN24", bloc_exp43, 4, 3, 4, 24);
        DEF_RUN("exp43 BM4 BN12", bloc_exp43, 4, 3, 4, 12);
        DEF_RUN("gen43 BM4 BN24", (bloc43<4,3>), 4, 3, 4, 24);
        DEF_RUN("gen42 BM4 BN24", (bloc43<4,2>), 4, 2, 4, 24);
        DEF_RUN("gen33 BM4 BN24", (bloc43<3,3>), 3, 3, 4, 24);
        // exp62 needs m divisible 6*BM; use RM=6 BM=2 => 12 rows divides? 1024 not divisible by 12; skip exact correctness, use BM=2 and rounding jobs with m_eff
        // test if speed promising with m=4096 maybe; skip for now
        printf("\n");
    }
    return 0;
}
