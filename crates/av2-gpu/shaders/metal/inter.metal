#include "prelude.metal"
#include "references_types.metal"
#include "parts_types.metal"
#include "wedge_types.metal"

// Inter prediction, AV2 specification section 7.13.3. A workgroup handles one part of
// a block: up to 16x16 luma samples and the chroma samples at the same position. Simple parts
// can have up to 64 rows, see merge_rows() in src/inter.rs. Parts do not depend on each other. av2_decoder::inter is the model; functions have
// similar names.
//
// Coordinates and motion vectors are in the order x, y here.

// Whether all parts are of the kind `Simple` in src/inter.rs. Without the code and memory for
// the others, more workgroups run at the same time.
constexpr constant bool SIMPLE = C0;
// The size of a threadgroup, see Shader::threads. It is that of a SIMD group of Apple's devices,
// so that barriers cost little. With 64, this shader is about a fifth slower.
constexpr constant int THREADS = 32;
constexpr constant uint SPECIAL =
    WARP | WARP << 1 | WEDGE | DIFFERENCE | BUILD_TIP | SEARCH | FLOW | STORE;
constexpr constant uint POSSIBLE = ~(SIMPLE ? SPECIAL : 0u);

// Samples after the horizontal filter, in rows of 16, for each reference.
constexpr constant int MAX_ROWS = SIMPLE ? 64 + 7 : 52;
// Predictions with the bilinear filter, for the search and for optical flow.
constexpr constant int WIDE = 24;
constexpr constant int ROUGH_SIZE = SIMPLE ? 1 : WIDE * WIDE;
constexpr constant int MASK_SIZE = SIMPLE ? 1 : 256;
constexpr constant int SADS = SIMPLE ? 1 : 25, CELLS = SIMPLE ? 1 : 16;

struct Track {
    int2 start;
    int2 step_;
};
struct Plain {
    int2 start;         // the sample that the first one of the part moves to
    int2 phase;         // of the filters
    int offset, stride;  // of the reference
    int across[8], down[8];
};

struct Shared {
    // Small types, because the less memory a threadgroup needs, the more of them run at the
    // same time. With 10 bits, the filters give values from -7161 to 23529.
    short filtered[2][MAX_ROWS * 16];
    ushort rough[2][ROUGH_SIZE];
    uchar mask[MASK_SIZE];
    int sads[SADS];
    int4 refinedMvs;    // like Part.mvs
    int4 flowMvs[CELLS];   // for each 4x4 block, in units of 1/16 sample
    int4 flowDeltas[CELLS];
    int flowSums[4][5];
    bool flowDone;       // whether optical flow has been applied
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
    threadgroup short (&filtered)[2][MAX_ROWS * 16] = shared_.filtered;
    threadgroup ushort (&rough)[2][ROUGH_SIZE] = shared_.rough;
    threadgroup uchar (&mask)[MASK_SIZE] = shared_.mask;
    threadgroup int (&sads)[SADS] = shared_.sads;
    threadgroup int4 (&refinedMvs) = shared_.refinedMvs;
    threadgroup int4 (&flowMvs)[CELLS] = shared_.flowMvs;
    threadgroup int4 (&flowDeltas)[CELLS] = shared_.flowDeltas;
    threadgroup int (&flowSums)[4][5] = shared_.flowSums;
    threadgroup bool (&flowDone) = shared_.flowDone;

#include "parts.metal"
#include "flow.metal"
#include "wedge.metal"

    Part part;
    bool has(uint flag) { return (part.flags & flag & POSSIBLE) != 0u; }

    int clip(int v) { return clamp(v, 0, (1 << bitDepth) - 1); }

    int referenceIndex(int list) { return int(part.references >> (8 * list) & 0xffu); }

    // ----- Positions in reference frames, with 10 fractional bits -----

    // `at` * 16 + `moved` is the position in units of 1/16 sample.
    int mapPosition(int at, int moved, int scale) {
        int origin = at * 16 + moved;
        if (scale == UNSCALED) return (origin << 6) + 32;
        // base = (origin + 8) * scale - (8 << 14) = 256 * high + low
        origin += 8;
        int high = (origin >> 8) * scale, low = (origin & 255) * scale - (8 << 14);
        bool negative = high + (low >> 8) < 0;
        return 32 + (negative ? high - ((128 - low) >> 8) : high + ((low + 128) >> 8));
    }

    // The motion vector scaling process, section 7.13.3.17.
    Track track(int list, int plane, int2 at, int2 mv, bool sixteenths) {
        int2 ss = plane > 0 ? subsampling : int2(0);
        int2 moved = sixteenths ? round2Signed(mv, ss) : (2 * mv) >> ss;
        int2 scale = references[referenceIndex(list)].scale;
        int2 start =
            int2(mapPosition(at.x, moved.x, scale.x), mapPosition(at.y, moved.y, scale.y));
        return Track{start, (scale + 8) >> 4};
    }

    // Limits are the first and last samples that can be read: x0, y0, x1, y1.
    int4 wholePlane(int list, int plane) {
        int index = referenceIndex(list);
        return int4(0, 0, references[index].planes[plane].width - 1,
            references[index].planes[plane].height - 1);
    }

    int4 around(Track t, int2 size, int4 whole, int2 before, int2 after) {
        int2 end = t.start + t.step_ * (size - 1);
        return int4(clamp((t.start >> 10) - before, int2(0), whole.zw),
            clamp((end >> 10) + after, int2(0), whole.zw));
    }

    // The get ref area process, section 7.13.3.4.
    int4 areaOf(int list, int plane, int2 at, int2 size, int2 mv) {
        bool2 four = equal(size, int2(4));
        return around(track(list, plane, at, mv, false), size, wholePlane(list, plane),
            select(int2(3), int2(1), four), select(int2(4), int2(2), four));
    }

    int referenceSample(int list, int plane, int2 at, int4 limits) {
        int index = referenceIndex(list);
        at = clamp(at, limits.xy, limits.zw);
        int i = references[index].planes[plane].offset
            + at.y * references[index].planes[plane].stride + at.x;
        return references[index].samples[i];
    }

    // A horizontal filter: the sum of samples from `at` on, weighted with `count` values
    // of the tables.
    int filterRow(int list, int plane, int2 at, int4 limits, int table, int count) {
        int sum = 0;
        if (at.x >= limits.x && at.x + count - 1 <= limits.z) {
            int index = referenceIndex(list);
            int i = references[index].planes[plane].offset
                + clamp(at.y, limits.y, limits.w) * references[index].planes[plane].stride + at.x;
            const device ushort* from = references[index].samples + i;
            for (int t = 0; t < count; t++) sum += tables[table + t] * int(from[t]);
            return sum;
        }
        for (int t = 0; t < count; t++) {
            sum += tables[table + t] * referenceSample(list, plane, at + int2(t, 0), limits);
        }
        return sum;
    }

    // ----- Refinement -----

    // A luma sample with the bilinear filter, for a reference that is not scaled.
    int bilinear(int list, int2 at, int2 mv, int4 limits) {
        int2 position = (at * 16 + 2 * mv) << 6;
        int2 whole = position >> 10, f = position >> 6 & 15;
        int rows[2];
        for (int dy = 0; dy < 2; dy++) {
            int sum = 8 * (16 - f.x) * referenceSample(list, 0, whole + int2(0, dy), limits);
            if (f.x > 0) sum += 8 * f.x * referenceSample(list, 0, whole + int2(1, dy), limits);
            rows[dy] = round2(sum, 3);
            if (f.y == 0) return round2(128 * rows[0], 11);
        }
        return round2(8 * ((16 - f.y) * rows[0] + f.y * rows[1]), 11);
    }

    // The difference of a sample in every second row for an offset, which is `candidate` in
    // units of samples.
    int differenceAt(int2 candidate, int width, int sample_) {
        int2 at = int2(sample_ % width, sample_ / width * 2) + 2;
        int2 a = at + candidate, b = at - candidate;
        return abs(clip(rough[0][a.y * WIDE + a.x]) - clip(rough[1][b.y * WIDE + b.x]));
    }

    // The search refine mv process, section 7.13.3.6. Sets refinedMvs.
    void search(int id, int2 position, int2 size, thread const int4* limits) {
        int4 mvs = part.mvs;
        const int LIMIT = (1 << 16) - 1;
        if (any(lessThan(mvs - 32, int4(-LIMIT))) || any(greaterThan(mvs + 16, int4(LIMIT)))) return;
        // Two more samples on each side of the part, and two for the offsets.
        for (int i = id; i < (size.x + 8) * (size.y + 8); i += THREADS) {
            int2 at = int2(i % (size.x + 8), i / (size.x + 8));
            for (int list = 0; list < 2; list++) {
                int2 mv = list == 0 ? mvs.xy : mvs.zw;
                rough[list][at.y * WIDE + at.x] = bilinear(list, position - 4 + at, mv, limits[list]);
            }
        }
        if (id < 25) sads[id] = 0;
        barrier();
        int2 wide = size + 4;
        int count = wide.x * (wide.y >> 1);
        if (has(ALLOW_CENTER)) {
            int sum = 0;
            for (int i = id; i < count; i += THREADS) sum += differenceAt(int2(0), wide.x, i);
            ADD(sads[12], sum);
            barrier();
            int center = sads[12] >> (bitDepth - 8);
            if (center - (center >> 3) < wide.x * wide.y * 2) return;
        }
        // The samples of all offsets but the one in the center, one after the other.
        int sample_ = id;
        for (int i = 0; i < 24; i++) {
            int index = i < 12 ? i : i + 1, sum = 0;
            for (; sample_ < count; sample_ += THREADS) {
                sum += differenceAt(int2(index % 5, index / 5) - 2, wide.x, sample_);
            }
            sample_ -= count;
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
            int2 offset = (int2(best % 5, best / 5) - 2) * 8;
            refinedMvs = mvs + int4(offset, -offset);
        }
        barrier();
    }

    int flowBlend(int2 d, int i) {
        return round2Signed(d.x * clip(rough[0][i]) - d.y * clip(rough[1][i]), bitDepth - 8);
    }

    // The compute gradient process: the derivative along x or y, for a part of `size`.
    int gradient(int2 d, int2 at, int2 along, int k, int size) {
        int i = at.y * WIDE + at.x, step_ = along.y * WIDE + along.x, last = size - 1;
        int v = 42 * (flowBlend(d, i + step_ * (min(k + 1, last) - k))
                         - flowBlend(d, i + step_ * (max(k - 1, 0) - k)))
            - 5 * (flowBlend(d, i + step_ * (min(k + 2, last) - k))
                         - flowBlend(d, i + step_ * (max(k - 2, 0) - k)));
        return round2Signed(k == 0 || k == last ? 2 * v : v, 7);
    }

    // The first part of the predict optflow block process, section 7.13.3.8, and the get
    // optflow based mv process. Sets flowMvs, flowDeltas and flowDone.
    void opticalFlow(int id, int2 position, int2 size, int n, thread const int4* limits) {
        if (id == 0) {
            flowDone = true;
            sads[0] = 0;
        }
        if (id < 20) flowSums[id / 5][id % 5] = 0;
        for (int i = id; i < size.x * size.y; i += THREADS) {
            int2 at = int2(i % size.x, i / size.x);
            for (int list = 0; list < 2; list++) {
                int2 mv = list == 0 ? refinedMvs.xy : refinedMvs.zw;
                rough[list][at.y * WIDE + at.x] = bilinear(list, position + at, mv, limits[list]);
            }
        }
        barrier();
        if (has(IN_TIP | BUILD_TIP)) {
            int sum = 0;
            for (int i = id; i < size.x * size.y; i += THREADS) {
                int at = i / size.x * WIDE + i % size.x;
                sum += abs(clip(rough[0][at]) - clip(rough[1][at]));
            }
            ADD(sads[0], sum);
            barrier();
            if (sads[0] >> (bitDepth - 8) < flowThreshold) {
                if (id == 0) flowDone = false;
                barrier();
                return;
            }
        }
        int2 d = flowDirections(references[referenceIndex(0)].distance,
            references[referenceIndex(1)].distance);
        if (d.x == 0) return;
        int2 blocks = size / n;
        for (int i = id; i < size.x * size.y; i += THREADS) {
            int2 at = int2(i % size.x, i / size.x);
            int j = at.y * WIDE + at.x;
            int u = gradient(d, at, int2(1, 0), at.x, size.x);
            int v = gradient(d, at, int2(0, 1), at.y, size.y);
            int w = round2Signed(clip(rough[0][j]) - clip(rough[1][j]), bitDepth - 8);
            int block = at.y / n * blocks.x + at.x / n;
            ADD(flowSums[block][0], u * u + 1);
            ADD(flowSums[block][1], v * v + 1);
            ADD(flowSums[block][2], u * v);
            ADD(flowSums[block][3], u * w);
            ADD(flowSums[block][4], v * w);
        }
        barrier();
        // One invocation for each 4x4 block.
        int2 cell = int2(id & 3, id >> 2);
        if (id < 16 && all(lessThan(cell * 4, size))) {
            int2 at = cell * 4 / n;
            threadgroup int* sums = flowSums[at.y * blocks.x + at.x];
            int2 flow = solveFlow(sums[0], sums[1], sums[2], sums[3], sums[4]);
            int4 delta = clamp(int4(-flow * d.x, -flow * d.y), -16, 16);
            const int LIMIT = 1 << 17;
            flowMvs[id] = clamp(refinedMvs * 2 + delta, -LIMIT, LIMIT - 1);
            flowDeltas[id] = delta;
        }
        barrier();
    }

    // ----- Prediction of a plane -----

    int plane, listCount, postRound, filter_;
    int2 ss, position, size;  // of the part in the plane
    int2 origin, originSize;  // of the area that moves as a whole
    // Whether to use flowMvs, and whether each block has its own limits.
    bool flow, ownLimits;
    int4 limits[2];
    // Blocks that are filtered on their own, and rows of filtered[] for each.
    int2 blockSize[2];
    int blockRows[2];

    // Whether the whole part moves by the same vector in a reference without scaling, as most
    // do. Then all of its samples have the same filters.
    bool plain[2];
    Plain plains[2];

    bool isWarped(int list) { return has(WARP << list); }

    // Without the search for better ones, no invocation has to wait for the shared value.
    int4 currentMvs() { return SIMPLE ? part.mvs : int4(refinedMvs); }

    int2 motionOf(int list, int2 block) {
        int4 mvs = currentMvs();
        if (flow) {
            int2 cell = (block * blockSize[list]) << ss >> 2;
            mvs = flowMvs[cell.y * 4 + cell.x];
        }
        return list == 0 ? mvs.xy : mvs.zw;
    }

    Track blockTrack(int list, int2 block) {
        return track(list, plane, origin + block * blockSize[list], motionOf(list, block), flow);
    }

    int subpelFilter(int n) {
        int index = n > 4 || filter_ == 3 ? filter_ : filter_ == 1 ? 5 : 4;
        return SUBPEL_FILTERS + index * 128;
    }

    // Where a warp moves a position of the plane to: the whole part and 16 fractional bits.
    void warpTarget(Warp warp, int2 at, thread int2& whole, thread int2& fraction) {
        at <<= ss;
        int x = (warp.params[2] - 65536) * at.x + warp.params[3] * at.y + warp.params[0];
        int y = warp.params[4] * at.x + (warp.params[5] - 65536) * at.y + warp.params[1];
        int2 moved = at + (int2(x, y) >> 16);
        whole = moved >> ss;
        fraction = ((moved & ss) << 16 | int2(x, y) & 0xffff) >> ss;
    }

    int warpPhase(int v) { return WARPED_FILTERS + (round2(v, 10) + 192) * 8; }
    int extWarpPhase(int fraction) { return EXT_WARPED_FILTERS + round2(fraction, 10) * 6; }

    // Multiplies a position by a scale.
    void scaleTarget(int2 scales, int axis, thread int2& wholes, thread int2& fractions) {
        int scale = scales[axis], whole = wholes[axis], fraction = fractions[axis];
        if (scale == UNSCALED) return;
        int product = whole * scale;
        int rest = (product & 0x3fff) << 2;
        // Halves are rounded away from zero.
        rest += int((uint(fraction) * uint(scale) + (whole < 0 ? 8191u : 8192u)) >> 14);
        wholes[axis] = (product >> 14) + (rest >> 16);
        fractions[axis] = rest & 0xffff;
    }

    // The first position of a 4x4 block of the extended warp and its fraction.
    void extWarpStart(int list, Warp warp, int2 block, thread int2& whole, thread int2& fraction) {
        warpTarget(warp, position + block * 4 + 2, whole, fraction);
        whole -= 2;
        int2 scale = references[referenceIndex(list)].scale;
        scaleTarget(scale, 0, whole, fraction);
        scaleTarget(scale, 1, whole, fraction);
    }

    int2 extWarpStep(int list) {
        return ((references[referenceIndex(list)].scale + 8) >> 4) << 6;
    }

    int4 extWarpLimits(int list, Warp warp, int2 block) {
        // They depend on the motion of 8x8 blocks.
        int2 at = position + (block >> 1) * 8, blockSize_ = min(originSize, int2(8));
        int2 center = (at + (blockSize_ >> 1)) << ss;
        int x = (warp.params[2] - 65536) * center.x + warp.params[3] * center.y + warp.params[0];
        int y = warp.params[4] * center.x + (warp.params[5] - 65536) * center.y + warp.params[1];
        const int LIMIT = (1 << 16) - 1;
        int2 mv = clamp(int2(x, y) >> 13, -LIMIT, LIMIT);
        mv = clamp(mv, warp.limits.xy, warp.limits.zw);
        return around(track(list, plane, at, mv, false), blockSize_, wholePlane(list, plane), int2(3),
            int2(4));
    }

    // The value for column `x` and row `row` of filtered[].
    int horizontal(int list, int x, int row) {
        int2 block = int2(x / blockSize[list].x, row / blockRows[list]);
        int j = x % blockSize[list].x, i = row % blockRows[list];
        if (isWarped(list)) {
            Warp warp = warps[part.warp + uint(list)];
            int2 whole, fraction;
            if (blockSize[list].x == 8) {
                // The block warp process, section 7.13.3.19
                warpTarget(warp, position + block * 8 + 4, whole, fraction);
                int phase = fraction.x + warp.shear.x * (j - 4) + warp.shear.y * (i - 7);
                return round2(filterRow(list, plane, whole + int2(j - 7, i - 7),
                    wholePlane(list, plane), warpPhase(phase), 8), 3);
            }
            // The extended block warp process, section 7.13.3.20
            extWarpStart(list, warp, block, whole, fraction);
            int p = fraction.x + extWarpStep(list).x * j;
            int2 at = whole + int2((p >> 16) - 2, i - 2);
            return round2(filterRow(list, plane, at, extWarpLimits(list, warp, block),
                extWarpPhase(p & 0xffff), 6), 3);
        }
        Track t = blockTrack(list, block);
        int2 offset = position - origin;
        int p = t.start.x + t.step_.x * (offset.x + j);
        int y = ((t.start.y + t.step_.y * offset.y) >> 10) + i - 3;
        int4 readable = limits[list];
        if (ownLimits) {
            int2 mv = list == 0 ? currentMvs().xy : currentMvs().zw;
            readable = areaOf(list, plane, origin + block * blockSize[list], blockSize[list], mv);
        }
        int n = flow ? blockSize[list].x : originSize.x;
        int taps = subpelFilter(n) + (p >> 6 & 15) * 8;
        return round2(filterRow(list, plane, int2((p >> 10) - 3, y), readable, taps, 8), 3);
    }

    int vertical(int list, int2 at) {
        int2 block = at / blockSize[list], inside = at % blockSize[list];
        int first = block.y * blockRows[list], taps, count = 8;
        if (isWarped(list)) {
            Warp warp = warps[part.warp + uint(list)];
            int2 whole, fraction;
            if (blockSize[list].x == 8) {
                warpTarget(warp, position + block * 8 + 4, whole, fraction);
                first += inside.y;
                taps = warpPhase(
                    fraction.y + warp.shear.z * (inside.x - 4) + warp.shear.w * (inside.y - 4));
            } else {
                extWarpStart(list, warp, block, whole, fraction);
                int p = fraction.y + extWarpStep(list).y * inside.y;
                first += p >> 16;
                taps = extWarpPhase(p & 0xffff);
                count = 6;
            }
        } else {
            Track t = blockTrack(list, block);
            int start = t.start.y + t.step_.y * (position.y - origin.y);
            int p = start + t.step_.y * inside.y;
            first += (p >> 10) - (start >> 10);
            taps = subpelFilter(flow ? blockSize[list].y : originSize.y) + (p >> 6 & 15) * 8;
        }
        int sum = 0;
        for (int i = 0; i < count; i++) {
            sum += tables[taps + i] * filtered[list][(first + i) * 16 + at.x];
        }
        return round2(sum, postRound);
    }

    void preparePlain(int list) {
        Track t = blockTrack(list, int2(0));
        int2 phase = t.start >> 6 & 15;
        int index = referenceIndex(list);
        plains[list].start = (t.start >> 10) + position - origin;
        plains[list].phase = phase;
        plains[list].offset = references[index].planes[plane].offset;
        plains[list].stride = references[index].planes[plane].stride;
        int across = subpelFilter(originSize.x) + phase.x * 8;
        int down = subpelFilter(originSize.y) + phase.y * 8;
        for (int i = 0; i < 8; i++) {
            plains[list].across[i] = tables[across + i];
            plains[list].down[i] = tables[down + i];
        }
    }

    // Like horizontal() and vertical(). The filters for phase 0 only have the weight 128 at
    // index 3.
    int plainHorizontal(int list, int x, int row) {
        int2 at = plains[list].start + int2(x, row - 3);
        int line = plains[list].offset
            + clamp(at.y, limits[list].y, limits[list].w) * plains[list].stride;
        const device ushort* picture = references[referenceIndex(list)].samples;
        if (plains[list].phase.x == 0) {
            int i = line + clamp(at.x, limits[list].x, limits[list].z);
            return int(picture[i]) << 4;
        }
        at.x -= 3;
        int sum = 0;
        if (at.x >= limits[list].x && at.x + 7 <= limits[list].z) {
            const device ushort* from = picture + line + at.x;
            for (int t = 0; t < 8; t++) sum += plains[list].across[t] * int(from[t]);
        } else {
            for (int t = 0; t < 8; t++) {
                int i = line + clamp(at.x + t, limits[list].x, limits[list].z);
                sum += plains[list].across[t]
                    * int(picture[i]);
            }
        }
        return round2(sum, 3);
    }

    int plainVertical(int list, int2 at) {
        int i = at.y * 16 + at.x;
        if (plains[list].phase.y == 0) return round2(filtered[list][i + 48] << 7, postRound);
        int sum = 0;
        for (int t = 0; t < 8; t++) sum += plains[list].down[t] * filtered[list][i + t * 16];
        return round2(sum, postRound);
    }

    int predicted(int list, int2 at) {
        return SIMPLE || plain[list] ? plainVertical(list, at) : vertical(list, at);
    }

    // Whether the sample at `at` moves to a position inside the reference frame.
    int isInside(int list, int2 at) {
        Track t = blockTrack(list, at / blockSize[list]);
        int2 p = (t.start >> 10) + position - origin + at % blockSize[list];
        int4 whole = wholePlane(list, plane);
        return int(all(greaterThanEqual(p, int2(0))) && all(lessThanEqual(p, whole.zw)));
    }

    int maskAt(int2 at) {
        int sum = 0;
        for (int dy = 0; dy <= ss.y; dy++)
            for (int dx = 0; dx <= ss.x; dx++)
                sum += mask[((at.y << ss.y) + dy) * 16 + (at.x << ss.x) + dx];
        return round2(sum, ss.x + ss.y);
    }

    int combined(int2 at, Wedge wedge) {
        int first = predicted(0, at);
        if (listCount == 1) return clip(first);
        int second = predicted(1, at);
        if (has(WEDGE | DIFFERENCE)) {
            int weight;
            if (has(WEDGE)) {
                weight = wedgeWeight(wedge, position - origin + at, ss);
                if (has(INVERSE)) weight = 64 - weight;
            } else if (plane == 0) {
                // The difference weight mask process, section 7.13.3.28
                weight = min(38 + (round2(abs(first - second), bitDepth - 8 + 4) >> 4), 64);
                if (has(INVERSE)) weight = 64 - weight;
                mask[at.y * 16 + at.x] = weight;
            } else {
                weight = maskAt(at);
            }
            return clip(round2(weight * first + (64 - weight) * second, 10));
        }
        if (has(FAVOR_INSIDE)) {
            int weight = 1 + isInside(0, at) - isInside(1, at);
            return clip(round2(weight * first + (2 - weight) * second, 5));
        }
        return clip(round2(part.weight * first + (16 - part.weight) * second, 8));
    }

    void predictPlane(int id, int2 lumaPosition, int2 lumaSize) {
        ss = plane > 0 ? subsampling : int2(0);
        position = lumaPosition >> ss;
        size = lumaSize >> ss;  // powers of two
        int log2W = findMSB(size.x);
        origin = int2(part.areaPosition & 0xffffu, part.areaPosition >> 16) >> ss;
        originSize = int2(part.areaSize & 0xffffu, part.areaSize >> 16) >> ss;
        listCount = has(plane > 0 ? CHROMA_COMPOUND : COMPOUND) ? 2 : 1;
        postRound = listCount == 2 ? 7 : 11;
        bool tip = has(IN_TIP | BUILD_TIP);
        filter_ = has(BUILD_TIP) || !has(IN_TIP | REFINE | FLOW) ? int(part.size >> 16 & 0xffu) : SHARP;

        // See predict_refined() and predict_part() of the model.
        bool limited = has(REFINE) ? has(SEARCH) || plane > 0 && has(FLOW)
                                   : has(LIMIT_CHROMA) && plane > 0;
        int4 limitMvs = part.mvs;
        flow = has(FLOW) && (plane > 0 || flowDone);
        int2 ownSize = size;
        ownLimits = false;
        if (flow && !limited) {
            if (plane > 0 && tip || has(BUILD_TIP) || has(IN_TIP) && has(REFINE)) {
                limited = true;
                limitMvs = currentMvs();
            }
        }
        if (flow && !(plane > 0 && tip)) {
            int n = !tip && all(lessThanEqual(lumaSize, int2(8))) ? 4 : 8;
            ownSize = max(int2(n) >> ss, int2(4));
            ownLimits = !limited && (tip || plane > 0 || all(ownSize == int2(8)));
            origin = position;
        }
        for (int list = 0; list < 2; list++) {
            blockSize[list] = ownSize;
            blockRows[list] = ownSize.y + 7;
            plain[list] = false;
            if (list >= listCount) continue;
            int2 scale = references[referenceIndex(list)].scale;
            bool scaled = !SIMPLE && any(scale != int2(UNSCALED));
            if (isWarped(list)) {
                bool shear = !scaled && all(greaterThanEqual(originSize, int2(8)))
                    && warps[part.warp + uint(list)].hasShear != 0;
                blockSize[list] = int2(shear ? 8 : 4);
                blockRows[list] = shear ? 15 : scaled ? 13 : 9;
            } else {
                if (scaled) {
                    blockRows[list] = (((ownSize.y - 1) * ((scale.y + 8) >> 4) + 1023) >> 10) + 8;
                }
                limits[list] = wholePlane(list, plane);
                if (limited) {
                    int2 mv = list == 0 ? limitMvs.xy : limitMvs.zw;
                    limits[list] = areaOf(list, plane, position, size, mv);
                }
                plain[list] = !scaled && (!flow || all(ownSize == size) && !ownLimits);
                if (plain[list]) preparePlain(list);
            }
        }

        for (int list = 0; list < listCount; list++) {
            if (SIMPLE || plain[list]) {
                // Without a vertical filter, only the rows of the part itself.
                bool only = plains[list].phase.y == 0;
                int first = only ? 3 : 0, count = (only ? size.y : size.y + 7) * size.x;
                for (int i = id; i < count; i += THREADS) {
                    int row = first + (i >> log2W), x = i & (size.x - 1);
                    filtered[list][row * 16 + x] = plainHorizontal(list, x, row);
                }
                continue;
            }
            int rows = (size.y + blockSize[list].y - 1) / blockSize[list].y * blockRows[list];
            for (int i = id; i < rows * size.x; i += THREADS) {
                int row = i >> log2W, x = i & (size.x - 1);
                filtered[list][row * 16 + x] = horizontal(list, x, row);
            }
        }
        barrier();
        Wedge wedge;
        if (has(WEDGE)) {
            int2 blockSize_ = int2(part.areaSize & 0xffffu, part.areaSize >> 16);
            wedge = findWedge(int(part.size >> 24), blockSize_);
        }
        for (int i = id; i < (size.x * size.y >> 1); i += THREADS) {
            int2 at = int2((i & ((size.x >> 1) - 1)) * 2, i >> (log2W - 1)), values;
            for (int x = 0; x < 2; x++) {
                values[x] = combined(at + int2(x, 0), wedge);
            }
            int2 p = position + at;
            int to = planes[plane].offset + p.y * planes[plane].stride + p.x;
            samples[to] = ushort(values.x);
            samples[to + 1] = ushort(values.y);
        }
        barrier();
    }

    void main_() {
        int id = int(localIndex);
        part = parts[firstPart + groupId.x];
        int2 lumaPosition = int2(part.position & 0xffffu, part.position >> 16);
        int2 lumaSize = int2(part.size & 0xffu, part.size >> 8 & 0xffu);

        if (!SIMPLE) {
            if (id == 0) refinedMvs = part.mvs;
            barrier();
        }
        if (has(LUMA)) {
            int4 areas[2];
            for (int list = 0; list < 2 && has(SEARCH | FLOW); list++) {
                int2 mv = list == 0 ? part.mvs.xy : part.mvs.zw;
                areas[list] = has(SEARCH) ? areaOf(list, 0, lumaPosition, lumaSize, mv)
                                          : wholePlane(list, 0);
            }
            if (has(SEARCH)) search(id, lumaPosition, lumaSize, areas);
            if (has(FLOW | STORE)) {
                if (id < 16) {
                    flowMvs[id] = currentMvs() * 2;
                    flowDeltas[id] = int4(0);
                }
                barrier();
            }
            bool small = !has(IN_TIP | BUILD_TIP) && all(lessThanEqual(lumaSize, int2(8)));
            if (has(FLOW)) opticalFlow(id, lumaPosition, lumaSize, small ? 4 : 8, areas);
            if (has(STORE)) {
                // For the motion field motion vector storage process, section 7.22
                int2 grid = int2(planes[0].width, planes[0].height) >> 3;
                int2 cell = int2(id & 1, id >> 1), at = (lumaPosition >> 3) + cell;
                if (id < 4 && all(lessThan(cell * 8, lumaSize)) && all(lessThan(at, grid))) {
                    int i = cell.y * 8 + cell.x * 2;
                    int4 change = flowDeltas[i];
                    if (small) change += flowDeltas[1] + flowDeltas[4] + flowDeltas[5];
                    int4 mvs = currentMvs()
                        + int4(round2Signed(change.xy, int2(small ? 3 : 1)),
                            round2Signed(change.zw, int2(small ? 3 : 1)));
                    // Longer ones are not used.
                    uint4 bits_ = uint4(clamp(mvs, -32768, 32767)) & 0xffffu;
                    refined[at.y * grid.x + at.x] = bits_.yw | bits_.xz << 16;
                }
            }
        }
        // Without a copy of the code for each plane.
        int lastPlane = has(CHROMA) ? planeCount - 1 : 0;
        for (plane = has(LUMA) ? 0 : 1; plane <= lastPlane; plane++) {
            predictPlane(id, lumaPosition, lumaSize);
        }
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
