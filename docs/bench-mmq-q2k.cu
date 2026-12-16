// bench-mmq-q2k.cu — standalone validation + throughput bench of vendored llama.cpp
// q2_K MMQ (int8 tensor-core) kernels vs known dp4a batchv3 figures.
//
// Validates numerics against exact host-side q2_K dequant + fp32 reference matmul,
// then measures TMAC/s at production expert shapes (rows 16384, cols 6144) for
// widths 8/16/32/72 across J tile widths. Activation quantization to q8_1_mmq
// (D2S6 layout for q2_K) is replicated host-side exactly from quantize.cu logic.
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_120 -I src/cuda/mmq -o docs/bench-mmq-q2k.exe ^
//        docs/bench-mmq-q2k.cu src/cuda/mmq/mmq-instance-q2_k.cu
//
// Host-side ggml symbols (context, pool, device info) are minimally implemented
// here — the vendored instance object file references them but llama.cpp's
// runtime (ggml-cuda.cu) is intentionally not vendored.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "mmq.cuh"

// Complete the forward-declared types held by unique_ptr in the context —
// they are never actually instantiated in this bench (null pointers), the
// empty definitions only satisfy the destructor's completeness requirement.
struct ggml_cuda_stream_context {};
struct ggml_cuda_internal_async {};

// ---------------------------------------------------------------------------
// Minimal host-side implementations of ggml cuda runtime symbols
// ---------------------------------------------------------------------------

static int g_current_device = 0;
static ggml_cuda_device_info g_info;

void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "ggml_cuda_error: %s: %s (%s:%d) %s\n", func, stmt, file, line, msg);
    exit(1);
}

void ggml_cuda_set_device(int device) {
    g_current_device = device;
    cudaSetDevice(device);
}

int ggml_cuda_get_device() {
    return g_current_device;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    return g_info;
}

bool ggml_cuda_pool_debug_enabled() {
    return false;
}

extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fprintf(stderr, "ggml_abort %s:%d: %s\n", file, line, fmt);
    exit(1);
}

// Simple cudaMalloc-backed pool implementing the vendored abstract interface.
struct simple_pool : ggml_cuda_pool {
    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr = nullptr;
        if (size == 0) size = 1;
        cudaMalloc(&ptr, size);
        *actual_size = size;
        return ptr;
    }
    void free(void * ptr, size_t) override {
        cudaFree(ptr);
    }
};

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) : device(device) {
    for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
        pools[device][s] = std::unique_ptr<ggml_cuda_pool>(new simple_pool());
    }
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context &, int, int) {
    return std::unique_ptr<ggml_cuda_pool>(new simple_pool());
}

// ---------------------------------------------------------------------------
// Host reference: exact q2_K dequant (bit-exact copy of ggml-quants.c logic)
// ---------------------------------------------------------------------------

static float fp16_to_fp32(uint16_t h) {
    __half hh = *reinterpret_cast<__half *>(&h);
    return __half2float(hh);
}
static uint16_t fp32_to_fp16(float f) {
    __half hh = __float2half(f);
    return *reinterpret_cast<uint16_t *>(&hh);
}

// block_q2_K layout: scales[16], qs[64], d (fp16), dmin (fp16) — 84 bytes total.
// Must match ggml-common.h exactly; verify with static_assert-ish runtime check.
struct hq2k {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d, dmin;
};

static void dequant_q2k_ref(const hq2k * x, float * y) {
    const float d = fp16_to_fp32(x->d);
    const float min = fp16_to_fp32(x->dmin);
    const uint8_t * q = x->qs;
    int is = 0;
    float * yy = y;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = x->scales[is++];
            float dl = d * (sc & 0xF), ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *yy++ = dl * (float)((q[l] >> shift) & 3) - ml;
            sc = x->scales[is++];
            dl = d * (sc & 0xF); ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) *yy++ = dl * (float)((q[l+16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}

// ---------------------------------------------------------------------------
// Host-side q8_1_mmq D2S6 quantization — exact replication of quantize.cu logic
// for q2_K (vals_per_scale 64, vals_per_sum 16, first 96 values only for sums)
// ---------------------------------------------------------------------------

static void quantize_row_d2s6_host(const float * x, int cols, int width, int cols_padded,
                                   std::vector<uint8_t> & out) {
    // out: block_q8_1_mmq array indexed ib = k_block*width + row, total
    // (cols_padded/128)*width blocks. sizeof(block_q8_1_mmq) = 128 + 16 = 144.
    const int nkb = cols_padded / 128;
    out.resize((size_t)nkb * width * sizeof(block_q8_1_mmq), 0);

    for (int j = 0; j < width; ++j) {
        const float * row = x + (size_t)j * cols;
        for (int kb = 0; kb < nkb; ++kb) {
            block_q8_1_mmq * y = reinterpret_cast<block_q8_1_mmq *>(out.data()) + (size_t)kb * width + j;
            memset(y, 0, sizeof(*y));
            // process two 64-value halves
            for (int half = 0; half < 2; ++half) {
                const int v0 = half * 64;
                float amax = 0.0f;
                for (int v = v0; v < v0 + 64; ++v) {
                    const int g = kb * 128 + v;
                    const float xv = g < cols ? row[g] : 0.0f;
                    amax = fmaxf(amax, fabsf(xv));
                }
                if (amax == 0.0f) amax = 1.0f;
                const float d_inv = 127.0f / amax;
                const float d = 1.0f / d_inv;
                y->d2s6[half] = __float2half(d);
                for (int v = v0; v < v0 + 64; ++v) {
                    const int g = kb * 128 + v;
                    const float xv = g < cols ? row[g] : 0.0f;
                    y->qs[v] = (int8_t)roundf(xv * d_inv);
                }
                // sums per 16 values, only for first 96 values of the block
                for (int sg = 0; sg < 4; ++sg) {
                    const int s0 = v0 + sg * 16;
                    if (s0 < 96) {
                        int sum_q = 0;
                        for (int v = s0; v < s0 + 16; ++v) sum_q += (int)y->qs[v];
                        y->d2s6[2 + s0 / 16] = __float2half(d * (float)sum_q);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    const int rows = 16384;   // expert_ff
    const int cols = 6144;    // embd
    const int widths[] = {8, 16, 32, 72};
    const int nwidths = 4;

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[+] device: %s cc %d.%d SMs %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    g_info.device_count = 1;
    g_info.physical_device_count = 1;
    g_info.devices[0].cc = prop.major * 100 + prop.minor * 10;
    g_info.devices[0].nsm = prop.multiProcessorCount;
    g_info.devices[0].smpb = prop.sharedMemPerBlock;
    g_info.devices[0].smpbo = prop.sharedMemPerBlockOptin;
    g_info.devices[0].warp_size = prop.warpSize;
    g_info.devices[0].total_vram = prop.totalGlobalMem;

    printf("[+] sizeof(block_q2_K traits): qk=%d\n", (int)ggml_cuda_type_traits<GGML_TYPE_Q2_K>::qk);
    if (sizeof(hq2k) != 84) {
        printf("[!] hq2k size mismatch: %zu != 84 — struct packing wrong\n", sizeof(hq2k));
        return 1;
    }

    // ---- generate random valid q2_K weights ----
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const int blocks_per_row = cols / 256;   // 24
    const size_t x_bytes = (size_t)rows * blocks_per_row * sizeof(hq2k);
    std::vector<uint8_t> hx(x_bytes);
    hq2k * hb = reinterpret_cast<hq2k *>(hx.data());
    for (size_t i = 0; i < (size_t)rows * blocks_per_row; ++i) {
        for (int b = 0; b < 16; ++b) hb[i].scales[b] = (uint8_t)byte_dist(rng);
        for (int b = 0; b < 64; ++b) hb[i].qs[b] = (uint8_t)byte_dist(rng);
        // sane nonzero superblock scales — magnitude affects fp range only
        hb[i].d = fp32_to_fp16(0.05f);
        hb[i].dmin = fp32_to_fp16(0.01f);
    }
    printf("[+] weights generated: %.1f MB\n", x_bytes / 1e6);

    // ---- dequant reference weights (fp32) ----
    std::vector<float> wref((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
            dequant_q2k_ref(&hb[r * blocks_per_row + b], &wref[(size_t)r * cols + b * 256]);
        }
    }
    printf("[+] reference dequant done\n");

    // device buffers
    void * dx = nullptr;
    cudaMalloc(&dx, x_bytes);
    cudaMemcpy(dx, hx.data(), x_bytes, cudaMemcpyHostToDevice);

    ggml_backend_cuda_context ctx(0);
    cudaStream_t stream = 0; // default stream fine for bench

    const int maxwidth = 72;
    std::vector<float> hact((size_t)maxwidth * cols);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    for (auto & v : hact) v = nd(rng);

    // ---- debug mode: impulse activations, output must equal exact weights ----
    if (argc > 1 && strcmp(argv[1], "impulse") == 0) {
        const int width = 8;
        for (auto & v : hact) v = 0.0f;
        for (int c = 0; c < width; ++c) hact[(size_t)c * cols + c * 641] = 1.0f; // impulse at k=c*641
        const int cols_padded = cols;
        std::vector<uint8_t> hq;
        quantize_row_d2s6_host(hact.data(), cols, width, cols_padded, hq);
        void * dy = nullptr;
        cudaMalloc(&dy, hq.size());
        cudaMemcpy(dy, hq.data(), hq.size(), cudaMemcpyHostToDevice);
        float * ddst = nullptr;
        cudaMalloc(&ddst, (size_t)rows * width * sizeof(float));
        cudaMemset(ddst, 0, (size_t)rows * width * sizeof(float));
        const int64_t s01 = blocks_per_row;
        const int64_t s12 = (int64_t)width * cols_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        mmq_args args = {
            (const char *)dx, GGML_TYPE_Q2_K, (const int *)dy, nullptr, nullptr, ddst, GGML_TYPE_F32,
            nullptr,
            (int64_t)cols, (int64_t)rows, (int64_t)width, s01, (int64_t)width, (int64_t)rows,
            1, 1, s01 * rows, s12, (int64_t)rows * width,
            1, 1, 0, s12, 0,
            1, 8, {}};
        mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("[!] impulse cuda error: %s\n", cudaGetErrorString(err)); return 1; }
        std::vector<float> out((size_t)rows * width);
        cudaMemcpy(out.data(), ddst, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        // expected: out[c*rows + r] = wref[r*cols + c*641]
        int bad = 0;
        for (int c = 0; c < 2; ++c) {
            for (int r = 0; r < 16; ++r) {
                const float exp = wref[(size_t)r * cols + c * 641];
                const float got = out[(size_t)c * rows + r];
                printf("c%d r%-3d got %+9.4f exp %+9.4f %s\n", c, r, got, exp,
                       fabsf(got - exp) > 0.01f ? "BAD" : "ok");
            }
        }
        for (int c = 0; c < width; ++c) {
            for (int r = 0; r < rows; ++r) {
                const float exp = wref[(size_t)r * cols + c * 641];
                if (fabsf(out[(size_t)c * rows + r] - exp) > 0.01f) ++bad;
            }
        }
        printf("[+] impulse test: %d/%d bad\n", bad, width * rows);
        return 0;
    }

    for (int wi = 0; wi < nwidths; ++wi) {
        const int width = widths[wi];
        const int cols_padded = ((cols + MATRIX_ROW_PADDING - 1) / MATRIX_ROW_PADDING) * MATRIX_ROW_PADDING;

        // host quantize activations
        std::vector<uint8_t> hq;
        quantize_row_d2s6_host(hact.data(), cols, width, cols_padded, hq);
        void * dy = nullptr;
        cudaMalloc(&dy, hq.size());
        cudaMemcpy(dy, hq.data(), hq.size(), cudaMemcpyHostToDevice);

        float * ddst = nullptr;
        cudaMalloc(&ddst, (size_t)rows * width * sizeof(float));

        // ---- validation run (first width only, J=8) ----
        // strides in type-element units per upstream mmq.cu
        const int64_t s01 = blocks_per_row;                        // x row stride in q2_K blocks
        const int64_t s02 = s01 * rows;                            // channel stride (unused)
        const int64_t s12 = (int64_t)width * cols_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = width * s12;
        const int64_t s1 = rows;                                   // dst col stride in floats
        const int64_t s2 = s1 * width;
        const int64_t s03 = 0, s3 = 0;

        for (int J : {8, 16, 32, 64, 128}) {
            const int ntj = (width + J - 1) / J;
            cudaMemset(ddst, 0, (size_t)rows * width * sizeof(float));
            mmq_args args = {
                (const char *)dx, GGML_TYPE_Q2_K, (const int *)dy, nullptr, nullptr, ddst, GGML_TYPE_F32,
                nullptr,
                (int64_t)cols, (int64_t)rows, (int64_t)width, s01, (int64_t)width, s1,
                1, 1, s02, s12, s2,
                1, 1, s03, s13, s3,
                (int64_t)ntj, J, {}};
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            cudaError_t err = cudaDeviceSynchronize();
            if (err != cudaSuccess) {
                printf("[!] width %d J %d: cuda error %s\n", width, J, cudaGetErrorString(err));
                continue;
            }

            // validate against reference for first (width,J) combo
            if (wi == 0 && J == 8) {
                std::vector<float> out((size_t)rows * width);
                cudaMemcpy(out.data(), ddst, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
                // reference: fp32 matmul on CPU — col-major dst: out[c*rows + r]
                int bad = 0, total = 0;
                double maxrel = 0.0;
                // reference uses quantized-then-dequantized activations: the kernel
                // mathematically computes against int8-quantized inputs, so the fp32
                // original activations are the wrong comparison baseline (int8 rounding
                // noise vs near-zero outputs looked like 22% structural error).
                for (int c = 0; c < width; ++c) {
                    std::vector<float> aq(cols);
                    for (int kb = 0; kb < cols / 128; ++kb) {
                        for (int half = 0; half < 2; ++half) {
                            const int v0 = kb * 128 + half * 64;
                            float amax = 0.0f;
                            for (int v = v0; v < v0 + 64; ++v) amax = fmaxf(amax, fabsf(hact[(size_t)c * cols + v]));
                            if (amax == 0.0f) amax = 1.0f;
                            const float d_inv = 127.0f / amax;
                            const float d = 1.0f / d_inv;
                            for (int v = v0; v < v0 + 64; ++v) {
                                const int8_t q = (int8_t)roundf(hact[(size_t)c * cols + v] * d_inv);
                                aq[v] = (float)q * d;
                            }
                        }
                    }
                    for (int r = 0; r < rows; r += 131) {  // sample rows for speed
                        double acc = 0.0;
                        const float * wr = &wref[(size_t)r * cols];
                        const float * ar = aq.data();
                        for (int k = 0; k < cols; ++k) acc += (double)wr[k] * ar[k];
                        const float got = out[(size_t)c * rows + r];
                        const double denom = fabs(acc) > 1.0 ? fabs(acc) : 1.0;
                        const double rel = fabs(got - acc) / denom;
                        maxrel = fmax(maxrel, rel);
                        if (rel > 0.02) ++bad;
                        ++total;
                    }
                }
                printf("[+] validation width %d J %d: %d/%d bad, maxrel %.4f %s\n",
                       width, J, bad, total, maxrel, bad == 0 ? "PASS" : "FAIL");
            }

            // timing
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0); cudaEventCreate(&t1);
            // warmup
            for (int i = 0; i < 3; ++i) mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            cudaDeviceSynchronize();
            cudaEventRecord(t0);
            const int iters = 20;
            for (int i = 0; i < iters; ++i) mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            cudaEventRecord(t1);
            cudaEventSynchronize(t1);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            ms /= iters;
            const double macs = (double)rows * cols * width;
            printf("[+] width %2d J %3d: %7.3f ms  %6.2f TMAC/s\n", width, J, ms, macs / ms / 1e9);
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }

        cudaFree(dy);
        cudaFree(ddst);
    }

    printf("[+] dp4a batchv3 reference figure: ~3.2-3.3 TMAC/s (session 6 measurements)\n");
    cudaFree(dx);
    return 0;
}
