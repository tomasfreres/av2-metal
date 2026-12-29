#include "prelude.metal"

constexpr constant int MIX_NONE = 0;
constexpr constant int MIX_LUMA = 1;
constexpr constant int TEMPLATE_WIDTH = 82;

// Mirrors Plane in src/grain.rs.
struct Push {
    int width, height;       // of the plane
    int shownWidth, shownHeight;
    int offset, stride;      // in samples
    int lumaStride;
    int lastLuma;            // last column of the shown luma samples
    int ssX, ssY;
    int bitDepth;
    int hasGrain;
    int templates;           // the following are positions in tables[]
    int scales;
    int offsets;             // x and y << 8 of each noise block
    int columns;             // noise blocks in a row
    int blockLog2;           // of the luma size
    int overlap;
    int scalingShift;
    int low, high;
    int mixing;              // MIX_NONE, MIX_LUMA or MIX_BOTH
    int chromaMult, lumaMult, mixOffset;
};

struct Shader {
    // Samples are packed two per word.
    const device ushort* source;
    device ushort* result;
    // Noise templates, scaling tables and block offsets.
    const device int* tables;
    constant Push& push;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const int width = push.width;
    const int height = push.height;
    const int shownWidth = push.shownWidth;
    const int shownHeight = push.shownHeight;
    const int offset = push.offset;
    const int stride = push.stride;
    const int lumaStride = push.lumaStride;
    const int lastLuma = push.lastLuma;
    const int ssX = push.ssX;
    const int ssY = push.ssY;
    const int bitDepth = push.bitDepth;
    const int hasGrain = push.hasGrain;
    const int templates = push.templates;
    const int scales = push.scales;
    const int offsets = push.offsets;
    const int columns = push.columns;
    const int blockLog2 = push.blockLog2;
    const int overlap = push.overlap;
    const int scalingShift = push.scalingShift;
    const int low = push.low;
    const int high = push.high;
    const int mixing = push.mixing;
    const int chromaMult = push.chromaMult;
    const int lumaMult = push.lumaMult;
    const int mixOffset = push.mixOffset;

    int round2(int v, int shift) { return (v + (1 << shift >> 1)) >> shift; }

    int samplePlane(int at) { return source[at]; }

    int noiseBlock(int2 block, int2 at) {
        int random = tables[offsets + block.y * columns + block.x];
        int2 start = int2(random & 0xff, random >> 8);
        start.x = ssX == 0 ? 9 + 2 * start.x : 6 + start.x;
        start.y = ssY == 0 ? 9 + 2 * start.y : 6 + start.y;
        at += start;
        return tables[templates + at.y * TEMPLATE_WIDTH + at.x];
    }

    // Blends the noise at distance `index` from the edge between two blocks.
    int blend(int before, int after, int index, int subsampling) {
        int2 weights = subsampling != 0 ? int2(23, 22) : index == 0 ? int2(27, 17) : int2(17, 27);
        int limit = 1 << (bitDepth - 1);
        return clamp(round2(before * weights.x + after * weights.y, 5), -limit, limit - 1);
    }

    int noiseStripe(int2 block, int2 at) {
        int g = noiseBlock(block, at);
        if (overlap != 0 && block.x > 0 && at.x < 2 >> ssX) {
            int old = noiseBlock(block - int2(1, 0), at + int2(1 << blockLog2 >> ssX, 0));
            g = blend(old, g, at.x, ssX);
        }
        return g;
    }

    int noiseImage(int2 at) {
        int2 sizeLog2 = blockLog2 - int2(ssX, ssY);
        int2 block = at >> sizeLog2;
        at -= block << sizeLog2;
        int g = noiseStripe(block, at);
        if (overlap != 0 && block.y > 0 && at.y < 2 >> ssY) {
            int old = noiseStripe(block - int2(0, 1), at + int2(0, 1 << sizeLog2.y));
            g = blend(old, g, at.y, ssY);
        }
        return g;
    }

    int scale(int index) {
        int shift = bitDepth - 8;
        int x = index >> shift;
        int first = tables[scales + x], next = tables[scales + x + 1];
        return first + round2((next - first) * (index - (x << shift)), shift);
    }

    int addGrain(int x, int y, int value) {
        if (x >= shownWidth || y >= shownHeight) return value;
        int index = value;
        if (mixing != MIX_NONE) {
            // Luma is the first plane.
            int row = (y << ssY) * lumaStride, lumaX = x << ssX;
            index = samplePlane(row + lumaX) + samplePlane(row + min(lumaX + ssX, lastLuma));
            index = (index + 1) >> 1;
            if (mixing != MIX_LUMA) {
                int sum = index * lumaMult + value * chromaMult;
                index = clamp((sum >> 6) + mixOffset, 0, (1 << bitDepth) - 1);
            }
        }
        int noise = round2(scale(index) * noiseImage(int2(x, y)), scalingShift);
        return clamp(value + noise, low, high);
    }

    void main_() {
        int2 at = int2(globalId.xy) * int2(2, 1);
        if (at.x >= width || at.y >= height) return;
        int to = offset + at.y * stride + at.x;
        for (int i = 0; i < 2; i++) {
            int value = source[to + i];
            if (hasGrain != 0) value = addGrain(at.x + i, at.y, value);
            result[to + i] = ushort(value);
        }
    }
};

kernel void run(const device ushort* source [[buffer(0)]],
    device ushort* result [[buffer(1)]],
    const device int* tables [[buffer(2)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    uint2 groupId = group + firstGroup;
    Shader shader{source, result, tables, push, groupId, index, groupId * size + inside};
    shader.main_();
}
