#include "prelude.metal"

constexpr constant uint LOG2_N = C0;

constexpr constant uint W = 1u << LOG2_N;   // coded width and height (square blocks)
constexpr constant uint N = W * W;
constexpr constant uint GROUP = 256;
constexpr constant uint ROUNDS = N > GROUP ? N / GROUP : 1u; // coded positions per invocation

struct FwdBlock {
    uint src;   // first residual of the block
    uint dst;   // first level of the block
    int q;      // the quantizer
    uint shift; // dequantization shift
    int cap;    // level limit
    uint flags; // unused so far
};

struct Push {
    uint first_block;
    uint block_count;
    uint dct_shift;
};

struct Shared {
    int tmp[N];
    int rows[N];
};

struct Shader {
    const device int* residuals;
    const device FwdBlock* blocks;
    const device int* kernels;
    device int* levels;
    constant Push& push;
    threadgroup Shared& shared_;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const uint first_block = push.first_block;
    const uint block_count = push.block_count;
    const uint dct_shift = push.dct_shift;
    threadgroup int (&tmp)[N] = shared_.tmp;
    threadgroup int (&rows)[N] = shared_.rows;

    // Kernels are stored by size (4, 8, 16, 32), then by type; the DCT is first.
    uint kernel_base(uint log2_n) {
        return log2_n == 2 ? 0u : log2_n == 3 ? 64u : log2_n == 4 ? 320u : 1344u;
    }

    int round2(int v, uint shift) {
        return (v + (1 << shift >> 1)) >> shift;
    }

    void main_() {
        FwdBlock b = blocks[groupId.x + first_block];
        // The residual of each coded position.
        for (uint k = 0; k < ROUNDS; k++) {
            uint pos = localIndex + k * GROUP;
            if (pos < N) tmp[pos] = residuals[b.src + pos];
        }
        barrier();
        // Row transform: rows[y][x] = round2(sum_j tmp[y][j] * K[x][j]).
        uint kb = kernel_base(LOG2_N);
        for (uint k = 0; k < ROUNDS; k++) {
            uint pos = localIndex + k * GROUP;
            if (pos >= N) continue;
            uint cx = pos % W;
            uint cy = pos / W;
            int sum = 0;
            for (uint j = 0; j < W; j++) {
                sum += tmp[cy * W + j] * kernels[kb + cx * W + j];
            }
            rows[pos] = round2(sum, dct_shift);
        }
        barrier();
        // Column transform, then quantization: level = round(coef * 2^shift / q).
        for (uint k = 0; k < ROUNDS; k++) {
            uint pos = localIndex + k * GROUP;
            if (pos >= N) continue;
            uint cx = pos % W;
            uint cy = pos / W;
            int sum = 0;
            for (uint i = 0; i < W; i++) {
                sum += rows[i * W + cx] * kernels[kb + cy * W + i];
            }
            int coef = round2(sum, dct_shift);
            int level = ((coef << b.shift) + b.q / 2) / b.q;
            levels[b.dst + pos] = clamp(level, -b.cap, b.cap);
        }
    }
};

kernel void run(const device int* residuals [[buffer(0)]],
    const device FwdBlock* blocks [[buffer(1)]],
    const device int* kernels [[buffer(2)]],
    device int* levels [[buffer(3)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{residuals, blocks, kernels, levels, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
