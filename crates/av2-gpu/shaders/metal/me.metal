#include "prelude.metal"

constexpr constant uint R = C0;
constexpr constant uint BS = C1;

constexpr constant uint GROUP = 256;
// Even MVs only, so that the chroma MV (half of it) stays on integer samples.
constexpr constant uint STEPS = R + 1;                       // MV components in [-R, R] step 2
constexpr constant uint CANDS = STEPS * STEPS;

struct MeBlock {
    uint cur_base;   // first sample of the current plane
    uint ref_base;   // first sample of the reference plane
    uint bx;         // block origin in the planes, in samples
    uint by;
    uint cur_stride;
    uint ref_stride;
    uint dst;        // output: MV row, MV col, SAD
};

struct Push {
    uint first_block;
    uint block_count;
};

struct Shared {
    uint best_sad[GROUP];
    int best_mv[GROUP]; // (row + R) << 8 | (col + R)
};

struct Shader {
    const device ushort* planes;
    const device MeBlock* blocks;
    device int* result;
    constant Push& push;
    threadgroup Shared& shared_;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const uint first_block = push.first_block;
    const uint block_count = push.block_count;
    threadgroup uint (&best_sad)[GROUP] = shared_.best_sad;
    threadgroup int (&best_mv)[GROUP] = shared_.best_mv;

    uint read_sample(uint base, uint stride, uint x, uint y) {
        uint at = base + y * stride + x;
        return planes[at];
    }

    void main_() {
        MeBlock b = blocks[groupId.x + first_block];
        uint tid = localIndex;
        // Each invocation tries CANDS / GROUP candidate vectors (at least one).
        uint first = tid * CANDS / GROUP;
        uint count = (tid + 1) * CANDS / GROUP - first;
        uint best = 0xffffffffu;
        int bmv = 0;
        for (uint k = 0; k < count; k++) {
            uint cand = first + k;
            int dr = 2 * int(cand / STEPS) - int(R);
            int dc = 2 * int(cand % STEPS) - int(R);
            // SAD of the current block against the reference moved by (dr, dc).
            uint sad = 0;
            for (uint j = 0; j < BS; j++) {
                for (uint i = 0; i < BS; i++) {
                    uint cur = read_sample(b.cur_base, b.cur_stride, b.bx + i, b.by + j);
                    int rx = int(b.bx + i) + dc;
                    int ry = int(b.by + j) + dr;
                    uint r = read_sample(b.ref_base, b.ref_stride, uint(rx), uint(ry));
                    sad += abs(int(cur) - int(r));
                }
            }
            if (sad < best) {
                best = sad;
                bmv = ((dr + int(R)) << 8) | (dc + int(R));
            }
        }
        best_sad[tid] = best;
        best_mv[tid] = bmv;
        barrier();
        // Tree reduction for the minimum.
        for (uint s = GROUP / 2; s > 0; s >>= 1) {
            if (tid < s) {
                if (best_sad[tid + s] < best_sad[tid]) {
                    best_sad[tid] = best_sad[tid + s];
                    best_mv[tid] = best_mv[tid + s];
                }
            }
            barrier();
        }
        if (tid == 0) {
            int mv = best_mv[0];
            result[b.dst] = (mv >> 8) - int(R); // row, in samples
            result[b.dst + 1] = (mv & 0xff) - int(R); // col
            result[b.dst + 2] = int(best_sad[0]);
        }
    }
};

kernel void run(const device ushort* planes [[buffer(0)]],
    const device MeBlock* blocks [[buffer(1)]],
    device int* result [[buffer(2)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{planes, blocks, result, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
