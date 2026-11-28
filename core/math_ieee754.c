#include "barellm_internal.h"

typedef union {
    float    f;
    uint32_t u;
} f32_bits_t;

float bare_fabsf(float x) {
    f32_bits_t b;
    b.f = x;
    b.u &= 0x7FFFFFFFu;
    return b.f;
}

float bare_rsqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    f32_bits_t b;
    b.f = x;
    b.u = 0x5F375A86u - (b.u >> 1);
    float y = b.f;
    float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

float bare_expf(float x) {
    if (x <= -87.3f) {
        return 0.0f;
    }
    if (x >= 88.7f) {
        return 3.4028234e38f;
    }
    float kf = x * 1.4426950408889634f;
    int32_t k = (int32_t)(kf + (kf >= 0.0f ? 0.5f : -0.5f));
    float r = x - (float)k * 0.693145751953125f
                - (float)k * 1.428606765330187e-6f;

    float p = 1.98412698e-4f;
    p = p * r + 1.38888889e-3f;
    p = p * r + 8.33333333e-3f;
    p = p * r + 4.16666667e-2f;
    p = p * r + 1.66666667e-1f;
    p = p * r + 5.00000000e-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    if (k < -126) {
        return 0.0f;
    }
    f32_bits_t scale;
    scale.u = (uint32_t)(k + 127) << 23;
    return p * scale.f;
}

float bare_logf(float x) {
    if (x <= 0.0f) {
        return -3.4028234e38f;
    }
    f32_bits_t b;
    b.f = x;
    int32_t e = (int32_t)(b.u >> 23) - 127;
    b.u = (b.u & 0x007FFFFFu) | 0x3F800000u;
    float m = b.f;
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float poly = 1.0f / 9.0f;
    poly = poly * t2 + 1.0f / 7.0f;
    poly = poly * t2 + 1.0f / 5.0f;
    poly = poly * t2 + 1.0f / 3.0f;
    poly = poly * t2 + 1.0f;
    return (float)e * 0.6931471805599453f + 2.0f * t * poly;
}

void bare_sincosf(float x, float *sin_out, float *cos_out) {
    float qf = x * 0.6366197723675814f;
    int32_t q = (int32_t)(qf + (qf >= 0.0f ? 0.5f : -0.5f));
    float r = x - (float)q * 1.57080078125f
                + (float)q * 4.455447196960449e-6f
                - (float)q * 9.9209357967923e-10f;
    float r2 = r * r;

    float sr = 2.75573192e-6f;
    sr = sr * r2 - 1.98412698e-4f;
    sr = sr * r2 + 8.33333333e-3f;
    sr = sr * r2 - 1.66666667e-1f;
    sr = sr * r2 + 1.0f;
    sr *= r;

    float cr = -2.75573192e-7f;
    cr = cr * r2 + 2.48015873e-5f;
    cr = cr * r2 - 1.38888889e-3f;
    cr = cr * r2 + 4.16666667e-2f;
    cr = cr * r2 - 5.00000000e-1f;
    cr = cr * r2 + 1.0f;

    switch ((uint32_t)q & 3u) {
        case 0u: *sin_out =  sr; *cos_out =  cr; break;
        case 1u: *sin_out =  cr; *cos_out = -sr; break;
        case 2u: *sin_out = -sr; *cos_out = -cr; break;
        default: *sin_out = -cr; *cos_out =  sr; break;
    }
}
