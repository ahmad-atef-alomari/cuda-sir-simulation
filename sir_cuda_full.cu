#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <cstring>
#include <cuda_runtime.h>

#define CUDA_CHECK(ans) do { gpuAssert((ans), __FILE__, __LINE__); } while(0)
inline void gpuAssert(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s %s %d\n", cudaGetErrorString(code), file, line);
        exit(code);
    }
}

enum State : uint8_t { S=0, I=1, R=2 };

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
    if (st == R) { next[idx] = R; return; }

    auto at = [&](int xx, int yy)->uint8_t {
        if (xx < 0) xx = 0;
        if (yy < 0) yy = 0;
        if (xx >= N) xx = N-1;
        if (yy >= N) yy = N-1;
        return curr[yy * N + xx];
    };

    int infected_neighbors = 0;
    infected_neighbors += (at(x-1,y) == I);
    infected_neighbors += (at(x+1,y) == I);
    infected_neighbors += (at(x,y-1) == I);
    infected_neighbors += (at(x,y+1) == I);

    if (infected_neighbors == 0) { next[idx] = S; return; }

    bool infected = false;
    for (int k=0; k<infected_neighbors; k++) {
        float r = (lcg(rng) & 0xFFFFFF) / float(0x1000000); // [0,1)
        if (r < beta) { infected = true; break; }
    }

    if (infected) {
        next[idx] = I;
        inf_days[idx] = 0;
    } else {
        next[idx] = S;
    }
}

__global__ void count_states(const uint8_t* st, int size, int* counts){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    atomicAdd(&counts[st[idx]], 1);
}

// ---- CPU baseline (serial) ----
static inline uint32_t lcg_cpu(uint32_t &x){
    x = 1664525u * x + 1013904223u;
    return x;
}

void sir_step_cpu(
    const uint8_t* curr,
    uint8_t* next,
    uint16_t* inf_days,
    int N,
    float beta,
    int recover_days,
    uint32_t seed
){
    int size = N*N;
    for(int idx=0; idx<size; idx++){
        int x = idx % N;
        int y = idx / N;
        uint8_t st = curr[idx];
        uint32_t rng = seed ^ (uint32_t)idx;

        if (st == I){
            uint16_t d = inf_days[idx];
            d++;
            if (d >= recover_days){
                next[idx] = R;
                inf_days[idx] = 0;
            } else {
                next[idx] = I;
                inf_days[idx] = d;
            }
            continue;
        }
        if (st == R){ next[idx] = R; continue; }

        auto at = [&](int xx, int yy)->uint8_t{
            if (xx < 0) xx = 0;
            if (yy < 0) yy = 0;
            if (xx >= N) xx = N-1;
            if (yy >= N) yy = N-1;
            return curr[yy*N + xx];
        };

        int k = 0;
        k += (at(x-1,y) == I);
        k += (at(x+1,y) == I);
        k += (at(x,y-1) == I);
        k += (at(x,y+1) == I);

        if (k == 0){ next[idx] = S; continue; }

        bool infected = false;
        for (int i=0; i<k; i++){
            float r = (lcg_cpu(rng) & 0xFFFFFF) / float(0x1000000);
            if (r < beta){ infected = true; break; }
        }

        if (infected){
            next[idx] = I;
            inf_days[idx] = 0;
        } else {
            next[idx] = S;
        }
    }
}

void count_cpu(const uint8_t* st, int size, int counts[3]){
    counts[0]=counts[1]=counts[2]=0;
    for(int i=0;i<size;i++) counts[st[i]]++;
}

struct Scenario {
    const char* name;
    int quarantine_step;      // step where beta is reduced
    float quarantine_factor;  // multiply beta by this after quarantine_step
    float vaccine_rate;       // fraction of population set to R at start
};

int main(int argc, char** argv){
    // Parameters (feel free to tweak)
    int N = 1024;
    int steps = 800;
    float beta0 = 0.15f;
    int recover_days = 25;
    int log_every = 10;

    // Scenarios: baseline, quarantine, vaccine+quarantine
    std::vector<Scenario> scenarios = {
        {"baseline",         -1,   1.0f, 0.00f},
        {"quarantine",       250,  0.45f, 0.00f},
        {"vaccine_quarantine",250, 0.45f, 0.10f},
    };

    // Initial infection seeding
    int initial_infected = 300;

    int size = N*N;
    int threads = (argc > 1) ? atoi(argv[1]) : 256;
    int blocks = (size + threads - 1) / threads;

    for(const auto& sc : scenarios){
        // ---------- init host ----------
        std::vector<uint8_t> h_init(size, S);
        std::vector<uint16_t> h_days_init(size, 0);

        // Vaccine at start: set fraction to R
        if (sc.vaccine_rate > 0.0f){
            int vaccinated = (int)(sc.vaccine_rate * size);
            // deterministic "spread" selection
            for(int i=0;i<vaccinated;i++){
                int idx = (i*2654435761u) % (uint32_t)size;
                h_init[idx] = R;
            }
        }

        // seed infections (avoid vacc. cells)
        int infected_done = 0;
        for(int i=0; infected_done < initial_infected && i < size; i++){
            int idx = (i*97u + 123u) % (uint32_t)size;
            if (h_init[idx] == S){
                h_init[idx] = I;
                infected_done++;
            }
        }
        // center infection
        int c = (N/2)*N + (N/2);
        if (h_init[c] == S) h_init[c] = I;

        // ---------- GPU alloc ----------
        uint8_t *d_a, *d_b;
        uint16_t *d_days;
        CUDA_CHECK(cudaMalloc(&d_a, size));
        CUDA_CHECK(cudaMalloc(&d_b, size));
        CUDA_CHECK(cudaMalloc(&d_days, size*sizeof(uint16_t)));

        CUDA_CHECK(cudaMemcpy(d_a, h_init.data(), size, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_days, h_days_init.data(), size*sizeof(uint16_t), cudaMemcpyHostToDevice));

        int *d_counts;
        CUDA_CHECK(cudaMalloc(&d_counts, 3*sizeof(int)));

        // CSV file for this scenario
        char csv_name[256];
        std::snprintf(csv_name, sizeof(csv_name), "sir_%s.csv", sc.name);
        FILE* fcsv = std::fopen(csv_name, "w");
        std::fprintf(fcsv, "step,S,I,R\n");

        // ---------- GPU simulate + log ----------
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));

        uint8_t *curr = d_a, *next = d_b;

        for(int t=0; t<=steps; t++){
            // logging
            if (t % log_every == 0){
                CUDA_CHECK(cudaMemset(d_counts, 0, 3*sizeof(int)));
                count_states<<<blocks, threads>>>(curr, size, d_counts);
                CUDA_CHECK(cudaGetLastError());
                int h_counts[3];
                CUDA_CHECK(cudaMemcpy(h_counts, d_counts, 3*sizeof(int), cudaMemcpyDeviceToHost));
                std::fprintf(fcsv, "%d,%d,%d,%d\n", t, h_counts[0], h_counts[1], h_counts[2]);
            }
            if (t == steps) break;

            float beta = beta0;
            if (sc.quarantine_step >= 0 && t >= sc.quarantine_step) beta = beta0 * sc.quarantine_factor;

            sir_step<<<blocks, threads>>>(curr, next, d_days, N, beta, recover_days, 1234u + t);
            CUDA_CHECK(cudaGetLastError());
            uint8_t* tmp = curr; curr = next; next = tmp;
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms_gpu = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_gpu, start, stop));

        std::fclose(fcsv);

        // ---------- CPU baseline (same init) ----------
        // (for fairness: use same initialization, same rules & steps)
        std::vector<uint8_t> c_a = h_init;
        std::vector<uint8_t> c_b(size, S);
        std::vector<uint16_t> c_days = h_days_init;

        auto t0 = std::chrono::high_resolution_clock::now();
        for(int t=0; t<steps; t++){
            float beta = beta0;
            if (sc.quarantine_step >= 0 && t >= sc.quarantine_step) beta = beta0 * sc.quarantine_factor;
            sir_step_cpu(c_a.data(), c_b.data(), c_days.data(), N, beta, recover_days, 1234u + t);
            c_a.swap(c_b);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms_cpu = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // final counts CPU
        int c_counts[3];
        count_cpu(c_a.data(), size, c_counts);

        // summary per scenario
        printf("Scenario: %s\n", sc.name);
        printf("  GPU time: %.3f ms (%.3f us/step)\n", ms_gpu, (ms_gpu*1000.0f)/steps);
        printf("  CPU time: %.3f ms (%.3f us/step)\n", ms_cpu, (ms_cpu*1000.0)/steps);
        printf("  Speedup:  %.2fx\n", ms_cpu / ms_gpu);
        printf("  Final CPU counts: S=%d I=%d R=%d\n\n", c_counts[0], c_counts[1], c_counts[2]);

        // cleanup
        cudaFree(d_counts);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_days);
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    return 0;
}
