#include "prelude.metal"
#include "references_types.metal"
#include "parts_types.metal"

// Inter prediction of TIP blocks with refined motion vectors, AV2 specification sections
// 7.13.3.4 to 7.13.3.12. This does the same as inter.comp, but only for parts with these
// properties, which allow to do it with much less work:
// - 8x8 luma samples and 4x4 samples of both chroma planes, with up to 10 bits
// - two references without scaling
// - refinement by optical flow and mostly by a search

// All samples that the part can read from each reference. For luma these are up to 15 rows
// from 0 on, for the chroma planes up to 7 rows from CHROMA_WINDOW on. Rows have a distance of
// 16, and U and V are next to each other. The first sample is at the position `low` of the
// `Area`, or one further if that is odd.
constexpr constant int CHROMA_WINDOW = 15 * 16;
// Samples after the horizontal filter in rows of 8, with the second reference in the high
// bits: 15 rows of luma, then 11 rows with U on the left and V on the right.
constexpr constant int LUMA_ROWS = 15, CHROMA_ROWS = 11;

// The samples that a part can read from a plane of a reference.
struct Area {
    int2 low, high;
};

struct Taps {
    int4 first, last;
};

// The size of a threadgroup, see Shader::threads. It is that of a SIMD group of Apple's devices,
// so that barriers cost little. With 64, this shader is about a fifth slower.
constexpr constant int THREADS = 32;

struct Shared {
    ushort window[2][(15 + 7) * 16];
    // Predictions with the bilinear filter from 4 samples above and left of the part on. The
    // second reference is in the high bits.
    uint rough[16 * 16];
    int sads[25];
    int difference;  // of both predictions, for optical flow
    // The part of the search in the refined motion, in whole samples. The second reference
    // moves the other way.
    int2 offset_;
    // For optical flow
    int blended[64];
    int flowSums[5];
    int4 finalMvs;  // the final motion in units of 1/16 sample
    uint filtered[(LUMA_ROWS + CHROMA_ROWS) * 8];
};

struct Shader {
    const device Part* parts;
    device ushort* samples;
    const device Warp* warps;
    const device Reference* references;
    const device int* tables;
    // Refined motion vectors for each 8x8 luma block, with 16 bits for each component.
    device uint2* refined;
    constant Push& push;
    threadgroup Shared& shared_;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const uint firstPart = push.firstPart;
    const int bitDepth = push.bitDepth;
    const int2 subsampling = push.subsampling;
    const int planeCount = push.planeCount;
    const int flowThreshold = push.flowThreshold;
    constant Plane* planes = push.planes;
    threadgroup ushort (&window)[2][(15 + 7) * 16] = shared_.window;
    threadgroup uint (&rough)[16 * 16] = shared_.rough;
    threadgroup int (&sads)[25] = shared_.sads;
    threadgroup int (&difference) = shared_.difference;
    threadgroup int2 (&offset_) = shared_.offset_;
    threadgroup int (&blended)[64] = shared_.blended;
    threadgroup int (&flowSums)[5] = shared_.flowSums;
    threadgroup int4 (&finalMvs) = shared_.finalMvs;
    threadgroup uint (&filtered)[(LUMA_ROWS + CHROMA_ROWS) * 8] = shared_.filtered;

#include "parts.metal"
#include "flow.metal"

    Part part;
    bool has(uint flag) { return (part.flags & flag) != 0u; }
    Area lumaAreas[2], chromaAreas[2];

    // The get ref area process, section 7.13.3.4. `start` is the first sample.
    Area areaOf(int index, int plane, int2 start, int size, int before, int after) {
        int2 last = int2(references[index].planes[plane].width,
            references[index].planes[plane].height) - 1;
        return Area{clamp(start - before, int2(0), last),
            clamp(start + size - 1 + after, int2(0), last)};
    }

    // Copies all samples that the part can read to the window.
    void loadWindow(int id, int list) {
        int index = int(part.references >> (8 * list) & 0xffu);
        const device ushort* picture = references[index].samples;
        Area luma = lumaAreas[list], chroma = chromaAreas[list];
        const ReferencePlane first = references[index].planes[0],
                             u = references[index].planes[1], v = references[index].planes[2];
        // Two samples per word: first 15 rows of 8 words, then 7 rows with 4 words of each plane.
        for (int i = id; i < 22 * 8; i += THREADS) {
            int row = i >> 3, column = i & 7, plane = 0;
            int2 low = luma.low, high = luma.high;
            if (row >= 15) {
                row -= 15;
                plane = 1 + (column >> 2);
                column &= 3;
                low = chroma.low;
                high = chroma.high;
            }
            int offset, stride;
            offset = plane == 0 ? first.offset : plane == 1 ? u.offset : v.offset;
            stride = plane == 0 ? first.stride : plane == 1 ? u.stride : v.stride;
            // Rows and columns after the last ones are not used.
            int2 at = min(int2((low.x >> 1) + column, low.y + row), int2(high.x >> 1, high.y));
            int from = offset + at.y * stride + at.x * 2;
            window[list][i * 2] = picture[from];
            window[list][i * 2 + 1] = picture[from + 1];
        }
    }

    // The index in the window for a sample of luma or of U.
    int windowRow(Area area, int y) { return (clamp(y, area.low.y, area.high.y) - area.low.y) * 16; }
    int windowColumn(Area area, int x) {
        return clamp(x, area.low.x, area.high.x) - (area.low.x & ~1);
    }

    // A value for fillRough(). `start` is the position of the part in the reference in units of
    // 1/16 sample.
    int bilinear(int list, int2 start, int2 at) {
        int2 whole = (start >> 4) - 4 + at, f = start & 15;
        Area area = lumaAreas[list];
        int left = windowColumn(area, whole.x), right = windowColumn(area, whole.x + 1);
        int row = windowRow(area, whole.y), below = windowRow(area, whole.y + 1);
        int first = (16 - f.x) * window[list][row + left] + f.x * window[list][row + right];
        int second = (16 - f.x) * window[list][below + left] + f.x * window[list][below + right];
        return ((16 - f.y) * first + f.y * second + 128) >> 8;
    }

    void fillRough(int4 start, int2 at) {
        rough[at.y * 16 + at.x] =
            uint(bilinear(0, start.xy, at) | bilinear(1, start.zw, at) << 16);
    }

    // The difference of a sample in every second row of 12x12 for an offset.
    int differenceAt(int2 candidate, int i) {
        int2 at = int2(i % 12, i / 12 * 2) + 2;
        int center = at.y * 16 + at.x, moved = candidate.y * 16 + candidate.x;
        return abs(int(rough[center + moved] & 0xffffu) - int(rough[center - moved] >> 16));
    }

    // Fills rough[] and does the search refine mv process, section 7.13.3.6. Sets offset_.
    void search(int id) {
        int2 position = int2(part.position & 0xffffu, part.position >> 16);
        int4 start = position.xyxy * 16 + 2 * part.mvs;
        const int LIMIT = (1 << 16) - 1, COUNT = 12 * 6;
        bool isAllowed = has(SEARCH) && all(greaterThanEqual(part.mvs - 32, int4(-LIMIT)))
            && all(lessThanEqual(part.mvs + 16, int4(LIMIT)));
        if (!isAllowed || has(ALLOW_CENTER)) {
            // First only the samples for the offset zero, which is mostly good enough: those of
            // differenceAt(), and the other rows of 8x8 for optical flow.
            for (int i = id; i < COUNT + 32; i += THREADS) {
                int j = i - COUNT;
                fillRough(start, j < 0 ? int2(i % 12, i / 12 * 2) + 2
                                       : int2(j & 7, j >> 3 << 1) + int2(4, 5));
            }
            barrier();
            if (!isAllowed) return;
            int sum = 0;
            for (int i = id; i < COUNT; i += THREADS) sum += differenceAt(int2(0), i);
            ADD(sads[12], sum);
            barrier();
            int center = sads[12] >> (bitDepth - 8);
            if (center - (center >> 3) < 12 * 12 * 2) return;
        }
        // Two more samples on each side of the part, and two for the offsets.
        for (int i = id; i < 256; i += THREADS) fillRough(start, int2(i & 15, i >> 4));
        barrier();
        // The samples of all offsets but the one in the center, one after the other.
        int i = id;
        for (int n = 0; n < 24; n++) {
            int index = n < 12 ? n : n + 1, sum = 0;
            for (; i < COUNT; i += THREADS) sum += differenceAt(int2(index % 5, index / 5) - 2, i);
            i -= COUNT;
            ADD(sads[index], sum);
        }
        barrier();
        if (id == 0) {
            int least = sads[12] >> (bitDepth - 8), best = 12;
            least = has(ALLOW_CENTER) ? least - (least >> 3) : 0x7fffffff;
            for (int i = 0; i < 25; i++) {
                int sad = sads[i] >> (bitDepth - 8);
                if (i != 12 && sad < least) {
                    least = sad;
                    best = i;
                }
            }
            offset_ = int2(best % 5, best / 5) - 2;
        }
        barrier();
    }

    // The compute gradient process: the derivative at position `k` of 8 with a distance of
    // `along` in blended[].
    int gradient(int i, int along, int k) {
        int v = 42 * (blended[i + along * (min(k + 1, 7) - k)] - blended[i + along * (max(k - 1, 0) - k)])
            - 5 * (blended[i + along * (min(k + 2, 7) - k)] - blended[i + along * (max(k - 2, 0) - k)]);
        return round2Signed(k == 0 || k == 7 ? 2 * v : v, 7);
    }

    // The first part of the predict optflow block process, section 7.13.3.8, and the get
    // optflow based mv process. Returns the change of the motion if `id` is zero.
    int4 opticalFlow(int id) {
        int2 d = flowDirections(references[part.references & 0xffu].distance,
            references[part.references >> 8 & 0xffu].distance);
        int differences[64 / THREADS], total = 0;
        for (int n = 0; n < 64 / THREADS; n++) {
            int i = id + n * THREADS, center = ((i >> 3) + 4) * 16 + (i & 7) + 4;
            int moved = offset_.y * 16 + offset_.x;
            int first = int(rough[center + moved] & 0xffffu);
            int second = int(rough[center - moved] >> 16);
            blended[i] = round2Signed(d.x * first - d.y * second, bitDepth - 8);
            differences[n] = first - second;
            total += abs(first - second);
        }
        ADD(difference, total);
        barrier();
        if (difference >> (bitDepth - 8) < flowThreshold || d.x == 0) return int4(0);
        int sums[5] = {0, 0, 0, 0, 0};
        for (int n = 0; n < 64 / THREADS; n++) {
            int i = id + n * THREADS;
            int u = gradient(i, 1, i & 7), v = gradient(i, 8, i >> 3);
            int w = round2Signed(differences[n], bitDepth - 8);
            sums[0] += u * u + 1;
            sums[1] += v * v + 1;
            sums[2] += u * v;
            sums[3] += u * w;
            sums[4] += v * w;
        }
        for (int i = 0; i < 5; i++) ADD(flowSums[i], sums[i]);
        barrier();
        if (id > 0) return int4(0);
        int2 flow = solveFlow(flowSums[0], flowSums[1], flowSums[2], flowSums[3], flowSums[4]);
        return clamp(int4(-flow * d.x, -flow * d.y), -16, 16);
    }

    // For the motion field motion vector storage process, section 7.22
    void store(int2 position, int4 mvs) {
        int2 grid = int2(planes[0].width, planes[0].height) >> 3, at = position >> 3;
        if (any(greaterThanEqual(at, grid))) return;
        // Longer ones are not used.
        uint4 bits_ = uint4(clamp(mvs, -32768, 32767)) & 0xffffu;
        refined[at.y * grid.x + at.x] = bits_.yw | bits_.xz << 16;
    }

    Taps loadTaps(int size, int phase) {
        int at = SUBPEL_FILTERS + (size > 4 ? SHARP : 4) * 128 + phase * 8;
        return Taps{int4(tables[at], tables[at + 1], tables[at + 2], tables[at + 3]),
            int4(tables[at + 4], tables[at + 5], tables[at + 6], tables[at + 7])};
    }

    // The horizontal filter for a sample. `start` is that of the part in whole samples.
    int horizontal(int list, Area area, int first, int2 start, int2 at, Taps taps) {
        int row = first + windowRow(area, start.y + at.y - 3), x = start.x + at.x - 3;
        int4 a, b;
        for (int t = 0; t < 4; t++) {
            a[t] = window[list][row + windowColumn(area, x + t)];
            b[t] = window[list][row + windowColumn(area, x + t + 4)];
        }
        int4 products = taps.first * a + taps.last * b;
        return (products.x + products.y + products.z + products.w + 4) >> 3;
    }

    int isInside(int2 at, int index, int plane) {
        int2 size = int2(references[index].planes[plane].width,
            references[index].planes[plane].height);
        return int(all(greaterThanEqual(at, int2(0))) && all(lessThan(at, size)));
    }

    void main_() {
        int id = int(localIndex);
        part = parts[firstPart + groupId.x];
        int2 position = int2(part.position & 0xffffu, part.position >> 16);
        int2 areaSize = int2(part.areaSize & 0xffffu, part.areaSize >> 16) >> 1;
        int2 index = int2(part.references & 0xffu, part.references >> 8 & 0xffu);
        for (int list = 0; list < 2; list++) {
            int2 mv = list == 0 ? part.mvs.xy : part.mvs.zw;
            lumaAreas[list] = areaOf(index[list], 0, position + (mv >> 3), 8, 3, 4);
            chromaAreas[list] = areaOf(index[list], 1, (position >> 1) + (mv >> 4), 4, 1, 2);
            loadWindow(id, list);
        }
        if (id < 25) sads[id] = 0;
        if (id < 5) flowSums[id] = 0;
        if (id == 0) {
            offset_ = int2(0);
            difference = 0;
        }
        barrier();

        search(id);
        int4 change = opticalFlow(id);
        if (id == 0) {
            int4 mvs = part.mvs + 8 * int4(offset_, -offset_);
            const int LIMIT = 1 << 17;
            finalMvs = clamp(mvs * 2 + change, -LIMIT, LIMIT - 1);
            if (has(STORE)) {
                store(position, mvs + int4(round2Signed(change.xy, int2(1)),
                    round2Signed(change.zw, int2(1))));
            }
        }
        barrier();

        // The position of the part in the references in units of 1/16 sample, of luma and chroma.
        int4 mvs = finalMvs;
        int4 lumaStart = position.xyxy * 16 + mvs;
        int4 chromaStart = (position.xyxy >> 1) * 16
            + int4(round2Signed(mvs.xy, int2(1)), round2Signed(mvs.zw, int2(1)));
        Taps lumaTaps[2], chromaTaps[2];
        lumaTaps[0] = loadTaps(8, lumaStart.x & 15);
        lumaTaps[1] = loadTaps(8, lumaStart.z & 15);
        chromaTaps[0] = loadTaps(areaSize.x, chromaStart.x & 15);
        chromaTaps[1] = loadTaps(areaSize.x, chromaStart.z & 15);
        for (int i = id; i < LUMA_ROWS * 8; i += THREADS) {
            int2 at = int2(i & 7, i >> 3);
            int first = horizontal(0, lumaAreas[0], 0, lumaStart.xy >> 4, at, lumaTaps[0]);
            int second = horizontal(1, lumaAreas[1], 0, lumaStart.zw >> 4, at, lumaTaps[1]);
            filtered[i] = uint(first & 0xffff | second << 16);
        }
        for (int i = id; i < CHROMA_ROWS * 8; i += THREADS) {
            int2 at = int2(i & 3, i >> 3);
            int window_ = CHROMA_WINDOW + (i & 4) * 2;
            int first = horizontal(0, chromaAreas[0], window_, chromaStart.xy >> 4, at, chromaTaps[0]);
            int second = horizontal(1, chromaAreas[1], window_, chromaStart.zw >> 4, at, chromaTaps[1]);
            filtered[LUMA_ROWS * 8 + i] = uint(first & 0xffff | second << 16);
        }
        barrier();

        // The vertical filter and the output: 32 pairs of samples of luma, 8 of each chroma plane.
        for (int i = id; i < 48; i += THREADS) {
            finish(i, position, areaSize, index, lumaStart, chromaStart);
        }
    }

    // The vertical filter and the output for pair `id` of samples.
    void finish(int id, int2 position, int2 areaSize, int2 index, int4 lumaStart, int4 chromaStart) {
        bool isLuma = id < 32;
        int plane = isLuma ? 0 : 1 + (id >> 1 & 1);
        int2 at = int2((id & 3) * 2, id >> 2);
        int from = at.y * 8 + at.x;
        if (!isLuma) {
            at = int2(at.x & 3, at.y - 8);
            from = (LUMA_ROWS + at.y) * 8 + (id & 3) * 2;
        }
        Taps down[2];
        for (int list = 0; list < 2; list++) {
            Taps luma = loadTaps(8, (list == 0 ? lumaStart.y : lumaStart.w) & 15);
            Taps chroma = loadTaps(areaSize.y, (list == 0 ? chromaStart.y : chromaStart.w) & 15);
            down[list].first = isLuma ? luma.first : chroma.first;
            down[list].last = isLuma ? luma.last : chroma.last;
        }
        int4 start = (isLuma ? lumaStart : chromaStart) >> 4;
        uint pair = 0;
        for (int x = 0; x < 2; x++) {
            int2 sums = int2(64);
            for (int t = 0; t < 4; t++) {
                int a = int(filtered[from + x + t * 8]), b = int(filtered[from + x + t * 8 + 32]);
                sums.x += down[0].first[t] * bitfieldExtract(a, 0, 16)
                    + down[0].last[t] * bitfieldExtract(b, 0, 16);
                sums.y += down[1].first[t] * (a >> 16) + down[1].last[t] * (b >> 16);
            }
            sums >>= 7;
            int2 weights = int2(part.weight, 16 - part.weight);
            if (has(FAVOR_INSIDE)) {
                int2 p = at + int2(x, 0);
                int first = isInside(start.xy + p, index[0], min(plane, 1));
                int second = isInside(start.zw + p, index[1], min(plane, 1));
                weights = 8 * (1 + int2(first - second, second - first));
            }
            int value = (weights.x * sums.x + weights.y * sums.y + 128) >> 8;
            pair |= uint(clamp(value, 0, (1 << bitDepth) - 1)) << (16 * x);
        }
        int2 p = (isLuma ? position : position >> 1) + at;
        int offset = plane == 0 ? planes[0].offset : plane == 1 ? planes[1].offset : planes[2].offset;
        int stride = plane == 0 ? planes[0].stride : plane == 1 ? planes[1].stride : planes[2].stride;
        int to = offset + p.y * stride + p.x;
        samples[to] = ushort(pair & 0xffffu);
        samples[to + 1] = ushort(pair >> 16);
    }
};

kernel void run(const device Part* parts [[buffer(0)]],
    device ushort* samples [[buffer(1)]],
    const device Warp* warps [[buffer(2)]],
    const device Reference* references [[buffer(3)]],
    const device int* tables [[buffer(4)]],
    device uint2* refined [[buffer(5)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{parts, samples, warps, references, tables, refined, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
