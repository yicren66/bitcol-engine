#pragma once
// Fast Walsh-Hadamard Transform (FWHT) orthogonal rotation, AVX2 FP32/FP16 helpers, 64B aligned memory.

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace bitcol {

constexpr int DIM = 128;
constexpr int NIBBLES = 32;      // 128 / 4
constexpr int CODE_BYTES = 16;   // 128 / 8
constexpr float INV_SQRT_DIM = 0.08838834764831844f; // 1 / sqrt(128)

inline void* aligned_alloc_64(size_t bytes) {
    size_t padded = (bytes + 63ULL) & ~63ULL;
    if (padded == 0) padded = 64;
#ifdef _WIN32
    return _aligned_malloc(padded, 64);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, padded) != 0) return nullptr;
    return ptr;
#endif
}

inline void aligned_free_64(void* ptr) {
    if (!ptr) return;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline uint16_t float_to_fp16(float x) {
    __m128 v = _mm_set_ss(x);
    __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(h, 0));
}

inline float fp16_to_float(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 f = _mm_cvtph_ps(v);
    return _mm_cvtss_f32(f);
}

// Provable upward-rounded (ceil) conversion from non-negative double -> FP16.
// Guarantees static_cast<double>(fp16_to_float(h)) >= x for all finite x >= 0.
inline uint16_t double_to_fp16_ceil(double x) {
    if (x <= 0.0) return 0u;
    if (x > 65504.0) return 0x7C00u; // +Inf in IEEE-754 binary16
    float xf = static_cast<float>(x);
    if (static_cast<double>(xf) < x) xf = std::nextafter(xf, INFINITY);
    __m128 v = _mm_set_ss(xf);
    __m128i hi = _mm_cvtps_ph(v, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    uint16_t h = static_cast<uint16_t>(_mm_extract_epi16(hi, 0));
    while (static_cast<double>(fp16_to_float(h)) < x && (h & 0x7FFFu) < 0x7C00u) {
        ++h;
    }
    return h;
}

// Convert 8 fp16 values in memory -> __m256 float
inline __m256 load8_fp16_to_ps(const uint16_t* ptr) {
    __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    return _mm256_cvtph_ps(h);
}

inline float dot128_avx2(const float* a, const float* b) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float dot128_fp16_f32_avx2(const uint16_t* a_f16, const float* b_f32) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m256 a0 = load8_fp16_to_ps(a_f16 + i);
        __m256 a1 = load8_fp16_to_ps(a_f16 + i + 8);
        acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b_f32 + i), acc0);
        acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b_f32 + i + 8), acc1);
    }
    __m256 sum = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Fast 2-round randomized orthogonal Walsh-Hadamard transform: P = H * D2 * H * D1
struct WHTRotator {
    alignas(32) float d1[DIM];
    alignas(32) float d2[DIM];

    explicit WHTRotator(uint64_t seed = 2027ULL) {
        init(seed);
    }

    void init(uint64_t seed) {
        // SplitMix64 deterministic Rademacher signs
        uint64_t x = seed;
        auto next_sign = [&]() -> float {
            x += 0x9e3779b97f4a7c15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            return (z & 1ULL) ? 1.0f : -1.0f;
        };
        for (int i = 0; i < DIM; ++i) d1[i] = next_sign();
        for (int i = 0; i < DIM; ++i) d2[i] = next_sign();
    }

    static inline void fwht128_inplace(float* v) {
        // 7-stage butterfly FWHT (stride = 1, 2, 4, 8, 16, 32, 64)
        for (int len = 1; len < DIM; len <<= 1) {
            int step = len << 1;
            for (int i = 0; i < DIM; i += step) {
                for (int j = 0; j < len; ++j) {
                    float a = v[i + j];
                    float b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        __m256 s = _mm256_set1_ps(INV_SQRT_DIM);
        for (int i = 0; i < DIM; i += 8) {
            __m256 x = _mm256_loadu_ps(v + i);
            _mm256_storeu_ps(v + i, _mm256_mul_ps(x, s));
        }
    }

    inline void rotate(const float* in, float* out) const {
        for (int i = 0; i < DIM; i += 8) {
            __m256 x = _mm256_loadu_ps(in + i);
            __m256 s = _mm256_load_ps(d1 + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(x, s));
        }
        fwht128_inplace(out);
        for (int i = 0; i < DIM; i += 8) {
            __m256 x = _mm256_loadu_ps(out + i);
            __m256 s = _mm256_load_ps(d2 + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(x, s));
        }
        fwht128_inplace(out);
    }
};

} // namespace bitcol
