// The counterpart of blit.vert and yuv.frag for Metal.
#include <metal_stdlib>
using namespace metal;

struct Params {
    int4 stride;  // row stride of the Y, U, V planes, in samples
    int2 size;    // visible luma size
    int2 misc;    // x: bits per sample, y: 1 monochrome, 2 4:2:0, 3 4:2:2, 4 4:4:4
};

struct Vertex {
    float4 position [[position]];
    float2 uv;
};

// Fullscreen triangle, no vertex buffers.
vertex Vertex blit(uint index [[vertex_id]]) {
    float2 uv = float2((index << 1) & 2, index & 2);
    return {float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), uv};
}

fragment float4 yuv(Vertex in [[stage_in]],
    const device ushort* planeY [[buffer(0)]],
    const device ushort* planeU [[buffer(1)]],
    const device ushort* planeV [[buffer(2)]],
    constant Params& params [[buffer(3)]]) {
    int2 at = min(int2(in.uv * float2(params.size)), params.size - 1);
    float s = float((1 << params.misc.x) - 1) / 255;  // one 8-bit step at this bit depth
    // Limited range: Y in [16, 235], C in [16, 240], in 8-bit units.
    float y = saturate((planeY[at.y * params.stride.x + at.x] - 16 * s) / (219 * s));
    float cb = 0, cr = 0;
    if (params.misc.y != 1) {
        int2 chroma = at >> int2(params.misc.y <= 3, params.misc.y == 2);
        cb = clamp((planeU[chroma.y * params.stride.y + chroma.x] - 128 * s) / (224 * s), -0.5, 0.5);
        cr = clamp((planeV[chroma.y * params.stride.z + chroma.x] - 128 * s) / (224 * s), -0.5, 0.5);
    }
    // BT.709 limited range to RGB.
    float3 rgb = float3(y + 1.5748 * cr, y - 0.1873 * cb - 0.4681 * cr, y + 1.8556 * cb);
    return float4(saturate(rgb), 1);
}
