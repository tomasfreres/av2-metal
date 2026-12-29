#include "prelude.metal"

constexpr constant uint LOG2_W = C0;
constexpr constant uint LOG2_H = C1;
constexpr constant uint ROW_SHIFT = C2;
constexpr constant uint COL_SHIFT = C3;
constexpr constant uint LOSSLESS = C4;
// Stores the residuals as 16-bit values instead of adding them to samples.
constexpr constant uint STORE = C5;

// Coefficients are coded for at most 32 frequencies per dimension.
// (min and max are not specialization constant expressions.)
constexpr constant uint LOG2_CW = LOG2_W > 5u ? 5u : LOG2_W;
constexpr constant uint LOG2_CH = LOG2_H > 5u ? 5u : LOG2_H;
constexpr constant uint W = 1u << LOG2_CW;
constexpr constant uint H = 1u << LOG2_CH;
constexpr constant uint N = W * H;
constexpr constant uint GROUP = 64;
constexpr constant uint BLOCKS = N < GROUP ? GROUP / N : 1u;
constexpr constant uint ROUNDS = N > GROUP ? N / GROUP : 1u;
constexpr constant bool RECTANGULAR = ((LOG2_W + LOG2_H) & 1u) == 1u;

constexpr constant uint IDENTITY = 1;
constexpr constant uint FDDT = 5;

struct Block {
    uint coefs;    // first coefficient; `nonzero` of them, row by row
    uint dst;      // first sample, even
    uint types;    // row type | column type << 4 | stride << 8 | ADD << 31
    uint nonzero;  // columns | rows << 16; the coefficients after them are zero
};

/// Set in `types`: add the residual to the samples of the frame (binding 4) instead of
/// storing it to the target (binding 3). Used for inter blocks whose prediction no blend
/// changes afterwards, so that the prediction pass has nothing left to do for them.
constexpr constant uint ADD = 1u << 31u;

struct Push {
    uint first_block;
    uint block_count;
    uint bit_depth;
};

struct Shared {
    int tmp[N * BLOCKS];
};

struct Shader {
    const device Block* blocks;
    const device int* coefs;
    const device int* kernels;
    device ushort* target;
    device ushort* frame;
    constant Push& push;
    threadgroup Shared& shared_;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const uint first_block = push.first_block;
    const uint block_count = push.block_count;
    const uint bit_depth = push.bit_depth;
    threadgroup int (&tmp)[N * BLOCKS] = shared_.tmp;

    int round2(int v, uint shift) {
        return (v + (1 << shift >> 1)) >> shift;
    }

    // Kernels are stored by size (4, 8, 16, 32), then by type. See kernel_table().
    uint kernel_offset(uint type, uint log2_n) {
        uint slot = type == 0 ? 0 : min(type, 4u) - 1;
        uint base = log2_n == 2 ? 0 : log2_n == 3 ? 64 : log2_n == 4 ? 320 : 1344;
        return base + (slot << 2 * log2_n);
    }

    int identity_scale(uint log2_n) {
        return log2_n == 2 ? 128 : log2_n == 3 ? 181 : log2_n == 4 ? 256 : 362;
    }

    int wht(int4 src, uint shift, uint i) {
        src >>= shift;
        int a = src.x + src.y;
        int d = src.z - src.w;
        int e = (a - d) >> 1;
        int b = e - src.w;
        int c = e - src.y;
        return i == 0 ? a - b : i == 1 ? b : i == 2 ? c : d + c;
    }

    int coefficient(uint at) {
        int c = coefs[at];
        return RECTANGULAR ? round2(c * 2896, 12) : c;
    }

    int row_transform(Block b, uint x, uint y) {
        uint count = b.nonzero & 0xffffu;
        uint line = b.coefs + y * count;
        if (LOSSLESS != 0) {
            return wht(int4(coefs[line], coefs[line + 1], coefs[line + 2], coefs[line + 3]), 3, x);
        }
        uint type = b.types & 15u;
        uint log2_n = LOG2_CW;
        int sum = 0;
        if (type == IDENTITY) {
            sum = x >= count ? 0 : coefficient(line + x) * identity_scale(log2_n);
        } else {
            uint k = kernel_offset(type, log2_n) + (type == FDDT ? W - 1 - x : x);
            for (uint j = 0; j < count; j++) {
                sum += kernels[k + j * W] * coefficient(line + j);
            }
        }
        int limit = 1 << (bit_depth + 7);
        return clamp(round2(sum, ROW_SHIFT), -limit, limit - 1);
    }

    int column_transform(Block b, uint base, uint x, uint y) {
        uint column = base + x;
        if (LOSSLESS != 0) {
            return wht(int4(tmp[column], tmp[column + 4], tmp[column + 8], tmp[column + 12]), 0, y);
        }
        uint type = b.types >> 4 & 15u;
        uint log2_n = LOG2_CH;
        int sum = 0;
        if (type == IDENTITY) {
            sum = tmp[column + y * W] * identity_scale(log2_n);
        } else {
            uint k = kernel_offset(type, log2_n) + (type == FDDT ? H - 1 - y : y);
            uint count = b.nonzero >> 16;
            for (uint j = 0; j < count; j++) {
                sum += kernels[k + j * H] * tmp[column + j * W];
            }
        }
        int limit = 1 << bit_depth;
        return clamp(round2(sum, COL_SHIFT), -limit, limit - 1);
    }

    void add_pair(uint at, int2 residual, bool toFrame) {
        if (STORE != 0u && !toFrame) {
            target[at] = ushort(residual.x);
            target[at + 1] = ushort(residual.y);
            return;
        }
        device ushort* to = (toFrame ? frame : target) + at;
        int2 sum = clamp(int2(to[0], to[1]) + residual, 0, (1 << bit_depth) - 1);
        to[0] = ushort(sum.x);
        to[1] = ushort(sum.y);
    }

    void main_() {
        uint first = groupId.x * BLOCKS;

        for (uint round = 0; round < ROUNDS; round++) {
            uint item = localIndex + round * GROUP;
            uint index = first + item / N;
            if (index < block_count) {
                Block b = blocks[first_block + index];
                uint i = item % N;
                uint y = i / W;
                tmp[item] = y < b.nonzero >> 16 ? row_transform(b, i % W, y) : 0;
            }
        }

        barrier();

        // Each invocation reconstructs pairs of horizontally adjacent samples.
        // 64-sample dimensions duplicate every residual.
        uint wide = LOG2_W > 5 ? 1 : 0;
        uint high = LOG2_H > 5 ? 1 : 0;
        for (uint round = 0; round < ROUNDS; round++) {
            uint item = localIndex + round * GROUP;
            uint index = first + item / N;
            if (index >= block_count || (item & 1u) != 0) {
                continue;
            }
            Block b = blocks[first_block + index];
            bool toFrame = (b.types & ADD) != 0u;
            uint base = item - item % N;
            uint x = item % W;
            uint y = item % N / W;
            int2 r = int2(column_transform(b, base, x, y), column_transform(b, base, x + 1, y));
            for (uint copy = 0; copy <= high; copy++) {
                uint at = b.dst + ((y << high) + copy) * (b.types >> 8 & 0xffffu) + (x << wide);
                if (wide == 0) {
                    add_pair(at, r, toFrame);
                } else {
                    add_pair(at, r.xx, toFrame);
                    add_pair(at + 2, r.yy, toFrame);
                }
            }
        }
    }
};

kernel void run(const device Block* blocks [[buffer(0)]],
    const device int* coefs [[buffer(1)]],
    const device int* kernels [[buffer(2)]],
    device ushort* target [[buffer(3)]],
    device ushort* frame [[buffer(4)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{blocks, coefs, kernels, target, frame, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
