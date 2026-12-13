#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(ans) do { gpuAssert((ans), __FILE__, __LINE__); } while(0)
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

enum State : uint8_t { S=0, I=1, R=2 };

// مولّد شبه-عشوائي بسيط لكل خلية (بدون curand) عشان العدوى
__device__ __forceinline__ uint32_t lcg(uint32_t &x) {
    x = 1664525u * x + 1013904223u;
    return x;
}

__global__ void sir_step(
    const uint8_t* __restrict__ curr,
    uint8_t* __restrict__ next,
    uint16_t* __restrict__ inf_days,
    int N,
    float beta,
    int recover_days,
    uint32_t seed
){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int size = N * N;
    if (idx >= size) return;

    int x = idx % N;
    int y = idx / N;

    uint8_t st = curr[idx];

    // seed per cell
    uint32_t rng = seed ^ (uint32_t)idx;

    if (st == I) {
        uint16_t d = inf_days[idx];
        d++;
        if (d >= recover_days) {
            next[idx] = R;
            inf_days[idx] = 0;
        } else {
            next[idx] = I;
            inf_days[idx] = d;
        }
        return;
    }

    if (st == R) {
        next[idx] = R;
        return;
    }

    // st == S: احسب عدد الجيران المصابين (4-neighborhood)
    int infected_neighbors = 0;

    auto at = [&](int xx, int yy)->uint8_t {
        // حدود "clamp"
        if (xx < 0) xx = 0;
        if (yy < 0) yy = 0;
        if (xx >= N) xx = N-1;
        if (yy >= N) yy = N-1;
        return curr[yy * N + xx];
    };

    infected_neighbors += (at(x-1,y) == I);
    infected_neighbors += (at(x+1,y) == I);
    infected_neighbors += (at(x,y-1) == I);
    infected_neighbors += (at(x,y+1) == I);

    if (infected_neighbors == 0) {
        next[idx] = S;
        return;
    }

    // احتمال العدوى: 1 - (1-beta)^(k)
    // نطبّقه بطريقة بسيطة بتجارب k مستقلة (أسهل للتقرير)
    bool infected = false;
    for (int k=0; k<infected_neighbors; k++) {
        float r = (lcg(rng) & 0xFFFFFF) / float(0x1000000); // [0,1)
        if (r < beta) { infected = true; break; }
    }

    if (infected) {
        next[idx] = I;
        inf_days[idx] = 0; // يبدأ العد من 0
    } else {
        next[idx] = S;
    }
}

__global__ void count_states(const uint8_t* st, int size, int* counts){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    atomicAdd(&counts[st[idx]], 1); // counts[0]=S, [1]=I, [2]=R
}

int main(){
    // إعدادات التجربة
    int N = 1024;              // جرّب 512/1024/2048
    int steps = 1000;
    float beta = 0.25f;        // احتمال العدوى لكل جار مصاب
    int recover_days = 14;     // التعافي بعد 14 خطوة (تمثل أيام)
    int size = N*N;

    std::vector<uint8_t> h_curr(size, S);
    std::vector<uint16_t> h_days(size, 0);

    // بداية العدوى: نقطة في الوسط + شوية نقاط عشوائية
    h_curr[(N/2)*N + (N/2)] = I;
    for (int i=0; i<200; i++){
        int x = (i*97) % N;
        int y = (i*57) % N;
        h_curr[y*N+x] = I;
    }

    uint8_t *d_a, *d_b;
    uint16_t *d_days;
    CUDA_CHECK(cudaMalloc(&d_a, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_days, size * sizeof(uint16_t)));

    CUDA_CHECK(cudaMemcpy(d_a, h_curr.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_days, h_days.data(), size*sizeof(uint16_t), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    // قياس وقت GPU (باستخدام cudaEvent)
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));

    uint8_t *curr = d_a, *next = d_b;
    for (int t=0; t<steps; t++){
        sir_step<<<blocks, threads>>>(curr, next, d_days, N, beta, recover_days, 1234u + t);
        CUDA_CHECK(cudaGetLastError());
        // swap
        uint8_t* tmp = curr; curr = next; next = tmp;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    // عدّ الحالات على GPU (3 أرقام فقط)
    int *d_counts;
    CUDA_CHECK(cudaMalloc(&d_counts, 3*sizeof(int)));
    CUDA_CHECK(cudaMemset(d_counts, 0, 3*sizeof(int)));
    count_states<<<blocks, threads>>>(curr, size, d_counts);
    CUDA_CHECK(cudaGetLastError());

    int h_counts[3];
    CUDA_CHECK(cudaMemcpy(h_counts, d_counts, 3*sizeof(int), cudaMemcpyDeviceToHost));

    printf("N=%d, steps=%d\n", N, steps);
    printf("GPU time: %.3f ms (%.3f us/step)\n", ms, (ms*1000.0f)/steps);
    printf("S=%d, I=%d, R=%d\n", h_counts[0], h_counts[1], h_counts[2]);

    cudaFree(d_counts);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_days);
    return 0;
}
