//! The HLSL helper prelude every converted program starts with.


pub(super) const PKRTZ: &str = "// f32 pair to f16 pair, rounding toward zero; fp32 denormals are flushed (float mode)\n\
uint f16rtz(uint x) {\n\
    uint s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = x & 0x7fffffu;\n\
    if (e == 0xffu) return s | (m != 0u ? 0x7e00u : 0x7c00u);\n\
    if (e == 0u) return s;\n\
    int h = int(e) - 127 + 15;\n\
    if (h >= 31) return s | 0x7bffu;\n\
    if (h <= 0) { uint sh = uint(14 - h); return sh > 24u ? s : s | ((m | 0x800000u) >> sh); }\n\
    return s | (uint(h) << 10) | (m >> 13);\n\
}\n\
uint pkrtz(uint a, uint b) { return f16rtz(a) | (f16rtz(b) << 16); }\n\
// f32 to f16, round to nearest even; f16 denormals kept, fp32 denormals are already flushed.\n\
uint f16rne(uint x) {\n\
    uint s = (x >> 16) & 0x8000u, e = (x >> 23) & 0xffu, m = (x & 0x7fffffu) | 0x800000u;\n\
    if (e == 0xffu) return s | ((x & 0x7fffffu) != 0u ? 0x7e00u : 0x7c00u);\n\
    if (e == 0u) return s;\n\
    int h = int(e) - 112;\n\
    if (h >= 31) return s | 0x7c00u;\n\
    uint sh = h > 0 ? 13u : uint(14 - h);\n\
    if (sh > 24u) return s;\n\
    uint q = m >> sh, rem = m & ((1u << sh) - 1u), hf = 1u << (sh - 1u);\n\
    if (rem > hf || (rem == hf && (q & 1u) != 0u)) q += 1u;\n\
    return h > 0 ? s | ((uint(h) << 10) + q - 0x400u) : s | q;\n\
}\n\
// Bit-field extracts (RDNA 2 guide, S_BFE/V_BFE): width 0 gives 0, width >= 32 the rest.\n\
uint bfe_u(uint x, uint off, uint width) { if (width == 0u) return 0u; uint v = x >> off; return width >= 32u ? v : v & ((1u << width) - 1u); }\n\
uint bfe_i(uint x, uint off, uint width) { if (width == 0u) return 0u; if (width >= 32u) return asuint(asint(x) >> off); uint v = bfe_u(x, off, width); uint s = 32u - width; return asuint(asint(v << s) >> s); }\n\
float ftz(float x) { return abs(x) < 1.17549435e-38f ? asfloat(asuint(x) & 0x80000000u) : x; }\n\
// V_FMA_F32: one rounding. On the card mad() (DXIL FMad, fused by the driver: proven by the
// reference check run on the card, REF_CARD=1). WARP does not fuse FMad, so the WARP check
// compiles with -DEXACT_FMA: the product exact in double; when the double sum lands on a float
// tie that the exact sum is not on (its TwoSum error is not 0), it is moved one double ulp
// toward the exact value before the float rounding (fp32 denormals flushed in and out).\n\
#ifdef EXACT_FMA\n\
float fmaf(float a, float b, float c) {\n\
    a = ftz(a); b = ftz(b); c = ftz(c);\n\
    double p = (double)a * (double)b, dc = (double)c, sm = p + dc, bb = sm - p;\n\
    double e = (p - (sm - bb)) + (dc - bb);\n\
    uint lo, hi; asuint(sm, lo, hi);\n\
    if (e != 0.0 && (lo & 0x1fffffffu) == 0x10000000u) { lo = ((e > 0.0) == (sm > 0.0)) ? lo + 1u : lo - 1u; sm = asdouble(lo, hi); }\n\
    return ftz((float)sm);\n\
}\n\
#else\n\
#define fmaf(a, b, c) mad(a, b, c)\n\
#endif\n\
// V_FMA_MIXLO/HI_F16: the exact a * b + c rounded once to f16. The double sum and its TwoSum
// error give the exact value; rounding it toward zero to f32 and setting the last bit when inexact
// (round to odd, 24 bits >= 11 + 2) makes the f16 rounding the single one.\n\
uint fma_rto(float a, float b, float c) {\n\
    a = ftz(a); b = ftz(b); c = ftz(c);\n\
    double p = (double)a * (double)b, dc = (double)c, sm = p + dc, bb = sm - p;\n\
    double e = (p - (sm - bb)) + (dc - bb);\n\
    float f = (float)sm;\n\
    if (abs((double)f) > abs(sm) || ((double)f == sm && e != 0.0 && ((e > 0.0) != (sm > 0.0)))) f = asfloat(asuint(f) - 1u);\n\
    if ((double)f != sm || e != 0.0) f = asfloat(asuint(f) | 1u);\n\
    return asuint(f);\n\
}\n\
uint amd_fma_f16(float a, float b, float c) { return f16rne(fma_rto(a, b, c)); }\n\
// V_CMP_CLASS (guide 12.6): bit 0 signaling NaN, 1 quiet NaN, 2 -inf, 3 -normal, 4 -denormal,
// 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf; tested on the raw bits.\n\
bool amd_class(uint s, uint e, uint f, uint emax, uint quiet, uint m) {\n\
    uint k;\n\
    if (e == emax) k = f != 0u ? ((f & quiet) != 0u ? 1u : 0u) : (s != 0u ? 2u : 9u);\n\
    else if (e == 0u) k = f == 0u ? (s != 0u ? 5u : 6u) : (s != 0u ? 4u : 7u);\n\
    else k = s != 0u ? 3u : 8u;\n\
    return (m >> k & 1u) != 0u;\n\
}\n\
bool amd_class32(uint x, uint m) { return amd_class(x >> 31, (x >> 23) & 0xffu, x & 0x7fffffu, 0xffu, 0x400000u, m); }\n\
bool amd_class16(uint x, uint m) { return amd_class((x >> 15) & 1u, (x >> 10) & 0x1fu, x & 0x3ffu, 0x1fu, 0x200u, m); }\n\
// 32 bits starting at any byte address of a raw view (vertex data need not be dword aligned).\n\
uint vb_bytes(ByteAddressBuffer b, uint a) { uint s = (a & 3u) * 8u; uint lo = b.Load(a & ~3u); if (s == 0u) return lo; return (lo >> s) | (b.Load((a & ~3u) + 4u) << (32u - s)); }\n\
uint amd_cvt_i32(float x) { return isnan(x) ? 0u : x >= 2147483648.0f ? 0x7fffffffu : x < -2147483648.0f ? 0x80000000u : asuint((int)x); }\n\
uint amd_cvt_u32(float x) { return isnan(x) ? 0u : x >= 4294967296.0f ? 0xffffffffu : x <= 0.0f ? 0u : (uint)x; }\n\
// Typed buffer element (DXGI format f at byte a; D3D's conversions: UNORM x / (2^n - 1), SNORM
// max(x / (2^(n-1) - 1), -1), FLOAT16 widened), then the view's component mapping (3 bits per
// component: 0-3 a channel, 4 zero, 5 one). Missing channels read 0, 0, 0, 1.\n\
uint amd_un(uint x, uint n) { return asuint((float)(x & ((1u << n) - 1u)) / (float)((1u << n) - 1u)); }\n\
uint amd_sn(uint x, uint n) { int v = asint(x << (32u - n)) >> (32u - n); return asuint(max((float)v / (float)((1u << (n - 1u)) - 1u), -1.0f)); }\n\
uint amd_si(uint x, uint n) { return asuint(asint(x << (32u - n)) >> (32u - n)); }\n\
uint amd_f1x(uint x, uint m) { uint e = (x >> m) & 31u, f = x & ((1u << m) - 1u); if (e == 31u) return f != 0u ? 0x7fc00000u : 0x7f800000u; if (e == 0u) return asuint((float)f * exp2(-14.0f - (float)m)); return ((e + 112u) << 23) | (f << (23u - m)); }\n\
uint4 amd_fmt(ByteAddressBuffer b, uint a, uint f, uint map) {\n\
    uint w0 = vb_bytes(b, a), w1 = 0u, w2 = 0u, w3 = 0u;\n\
    uint4 r = uint4(0u, 0u, 0u, 0x3f800000u);\n\
    bool ints = false;\n\
    if (f >= 2u && f <= 4u) { w1 = vb_bytes(b, a + 4u); w2 = vb_bytes(b, a + 8u); w3 = vb_bytes(b, a + 12u); r = uint4(w0, w1, w2, w3); ints = f != 2u; }\n\
    else if (f >= 6u && f <= 8u) { w1 = vb_bytes(b, a + 4u); w2 = vb_bytes(b, a + 8u); r.xyz = uint3(w0, w1, w2); ints = f != 6u; }\n\
    else if (f >= 16u && f <= 18u) { w1 = vb_bytes(b, a + 4u); r.xy = uint2(w0, w1); ints = f != 16u; }\n\
    else if (f >= 41u && f <= 43u) { r.x = w0; ints = f != 41u; }\n\
    else if (f >= 10u && f <= 14u) { w1 = vb_bytes(b, a + 4u); uint4 h = uint4(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, w1 >> 16);\n\
        if (f == 10u) r = uint4(asuint(f16tof32(h.x)), asuint(f16tof32(h.y)), asuint(f16tof32(h.z)), asuint(f16tof32(h.w)));\n\
        else if (f == 11u) r = uint4(amd_un(h.x, 16u), amd_un(h.y, 16u), amd_un(h.z, 16u), amd_un(h.w, 16u));\n\
        else if (f == 12u) { r = h; ints = true; }\n\
        else if (f == 13u) r = uint4(amd_sn(h.x, 16u), amd_sn(h.y, 16u), amd_sn(h.z, 16u), amd_sn(h.w, 16u));\n\
        else { r = uint4(amd_si(h.x, 16u), amd_si(h.y, 16u), amd_si(h.z, 16u), amd_si(h.w, 16u)); ints = true; } }\n\
    else if (f >= 34u && f <= 38u) { uint2 h = uint2(w0 & 0xffffu, w0 >> 16);\n\
        if (f == 34u) r.xy = uint2(asuint(f16tof32(h.x)), asuint(f16tof32(h.y)));\n\
        else if (f == 35u) r.xy = uint2(amd_un(h.x, 16u), amd_un(h.y, 16u));\n\
        else if (f == 36u) { r.xy = h; ints = true; }\n\
        else if (f == 37u) r.xy = uint2(amd_sn(h.x, 16u), amd_sn(h.y, 16u));\n\
        else { r.xy = uint2(amd_si(h.x, 16u), amd_si(h.y, 16u)); ints = true; } }\n\
    else if (f >= 54u && f <= 59u && f != 55u) { uint h = w0 & 0xffffu;\n\
        if (f == 54u) r.x = asuint(f16tof32(h)); else if (f == 56u) r.x = amd_un(h, 16u); else if (f == 57u) { r.x = h; ints = true; }\n\
        else if (f == 58u) r.x = amd_sn(h, 16u); else { r.x = amd_si(h, 16u); ints = true; } }\n\
    else if ((f >= 28u && f <= 32u && f != 29u) || f == 87u) { uint4 q = uint4(w0 & 0xffu, (w0 >> 8) & 0xffu, (w0 >> 16) & 0xffu, w0 >> 24);\n\
        if (f == 87u) q = q.zyxw;\n\
        if (f == 28u || f == 87u) r = uint4(amd_un(q.x, 8u), amd_un(q.y, 8u), amd_un(q.z, 8u), amd_un(q.w, 8u));\n\
        else if (f == 30u) { r = q; ints = true; }\n\
        else if (f == 31u) r = uint4(amd_sn(q.x, 8u), amd_sn(q.y, 8u), amd_sn(q.z, 8u), amd_sn(q.w, 8u));\n\
        else { r = uint4(amd_si(q.x, 8u), amd_si(q.y, 8u), amd_si(q.z, 8u), amd_si(q.w, 8u)); ints = true; } }\n\
    else if (f >= 49u && f <= 52u) { uint2 q = uint2(w0 & 0xffu, (w0 >> 8) & 0xffu);\n\
        if (f == 49u) r.xy = uint2(amd_un(q.x, 8u), amd_un(q.y, 8u)); else if (f == 50u) { r.xy = q; ints = true; }\n\
        else if (f == 51u) r.xy = uint2(amd_sn(q.x, 8u), amd_sn(q.y, 8u)); else { r.xy = uint2(amd_si(q.x, 8u), amd_si(q.y, 8u)); ints = true; } }\n\
    else if (f >= 61u && f <= 64u) { uint q = w0 & 0xffu;\n\
        if (f == 61u) r.x = amd_un(q, 8u); else if (f == 62u) { r.x = q; ints = true; } else if (f == 63u) r.x = amd_sn(q, 8u); else { r.x = amd_si(q, 8u); ints = true; } }\n\
    else if (f == 24u) r = uint4(amd_un(w0, 10u), amd_un(w0 >> 10, 10u), amd_un(w0 >> 20, 10u), amd_un(w0 >> 30, 2u));\n\
    else if (f == 25u) { r = uint4(w0 & 0x3ffu, (w0 >> 10) & 0x3ffu, (w0 >> 20) & 0x3ffu, w0 >> 30); ints = true; }\n\
    else if (f == 26u) r.xyz = uint3(amd_f1x(w0 & 0x7ffu, 6u), amd_f1x((w0 >> 11) & 0x7ffu, 6u), amd_f1x(w0 >> 22, 5u));\n\
    else return uint4(0u, 0u, 0u, 0u);\n\
    uint one = ints ? 1u : 0x3f800000u;\n\
    if (ints && r.w == 0x3f800000u && !(f == 3u || f == 4u || f == 12u || f == 14u || f == 25u || f == 30u || f == 32u)) r.w = 1u;\n\
    uint4 o;\n\
    [unroll] for (uint i = 0u; i < 4u; i++) { uint s = (map >> (3u * i)) & 7u; o[i] = s < 4u ? r[s] : s == 5u ? one : 0u; }\n\
    return o;\n\
}\n";
