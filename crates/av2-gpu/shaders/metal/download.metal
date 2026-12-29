#include "prelude.metal"
// Packs samples of 8 bits, which decoded pictures store with 16 bits each.

kernel void run(const device ushort* source [[buffer(0)]],
    device uchar4* result [[buffer(1)]],
    constant uint* sizes [[buffer(26)]],  // of the buffers in bytes
    constant int& firstGroup [[buffer(28)]],
    uint group [[threadgroup_position_in_grid]],
    uint inside [[thread_index_in_threadgroup]]) {
    uint at = (uint(firstGroup) + group) * 256 + inside;
    if (at >= sizes[1] / 4 || at >= sizes[0] / 8) return;
    const device ushort* from = source + at * 4;
    result[at] = uchar4(from[0], from[1], from[2], from[3]);
}
