// The few NEON intrinsics reuse_engine.c uses, on SSE/FMA, so the engine's 4-wide math builds on x86 (Windows).
#include <immintrin.h>
typedef __m128 float32x4_t; typedef __m128i int32x4_t; typedef __m128 uint32x4_t;
#define NOFOLD(v) __asm__("" : "+x"(v))
#define vld1q_f32(p) _mm_loadu_ps(p)
#define vst1q_f32(p, v) _mm_storeu_ps(p, v)
#define vdupq_n_f32(x) _mm_set1_ps(x)
#define vaddq_f32 _mm_add_ps
#define vsubq_f32 _mm_sub_ps
#define vmulq_f32 _mm_mul_ps
#define vmaxq_f32 _mm_max_ps
#define vminq_f32 _mm_min_ps
#define vaddq_s32 _mm_add_epi32
#define vshlq_n_s32 _mm_slli_epi32
#define vreinterpretq_f32_s32 _mm_castsi128_ps
#define vreinterpretq_s32_f32 _mm_castps_si128
#define vcgtq_f32 _mm_cmpgt_ps
#define vcltq_f32 _mm_cmplt_ps
static inline float32x4_t vfmaq_f32(float32x4_t a, float32x4_t b, float32x4_t c) { return _mm_fmadd_ps(b, c, a); }
static inline float32x4_t vmulq_n_f32(float32x4_t a, float s) { return _mm_mul_ps(a, _mm_set1_ps(s)); }
static inline float32x4_t vabsq_f32(float32x4_t a) { return _mm_andnot_ps(_mm_set1_ps(-0.f), a); }
static inline float32x4_t vbslq_f32(uint32x4_t m, float32x4_t a, float32x4_t b) { return _mm_blendv_ps(b, a, m); }
static inline float vaddvq_f32(float32x4_t a) { a = _mm_add_ps(a, _mm_movehl_ps(a, a)); return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1))); }
