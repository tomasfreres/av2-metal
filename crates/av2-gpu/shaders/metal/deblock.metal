#include "prelude.metal"
#include "filters_types.metal"

// Deblocking filter, AV2 specification section 7.17. An invocation handles the
// left (pass 0) or top (pass 1) edge of a 4x4 unit.
//
// Edges of one pass can run in any order: the samples that a filter reads
// include none that the filter of a neighbouring edge changes, and edges never
// change the same sample.

constexpr constant int Q_FIRST[9] = {45, 43, 40, 35, 32, 32, 32, 32, 32};
constexpr constant int W_MULT[8] = {85, 51, 37, 28, 23, 20, 17, 15};
constexpr constant int THRESH_MULTS[8] = {32, 25, 19, 19, 18, 18, 17, 17};

struct Shader {
    constant Frame& frame;
    // One word for each 4x4 unit of luma and of chroma, see units.comp.
    device uint* units;
    device ushort* a;
    device ushort* b;
    device ushort* c;
    const device int* side;
    const device int* tables;
    constant Push& push;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const int planeIndex = push.planeIndex;
    const int pass = push.pass;
    const int bitDepth = frame.bitDepth;
    const int miRows = frame.miRows;
    const int miCols = frame.miCols;
    const int cellCols = frame.cellCols;
    const int cells = frame.cells;
    const int cdefStrengths = frame.cdefStrengths;
    const int subclasses = frame.subclasses;
    const int classBias = frame.classBias;
    const int cdefDamping = frame.cdefDamping;
    const int lumaFilter = frame.lumaFilter;
    const int pcWienerSet = frame.pcWienerSet;
    const int gdf = frame.gdf;
    const int gdfReference = frame.gdfReference;
    const int gdfPixScale = frame.gdfPixScale;
    constant int* transformLists = frame.transformLists;
    const int blockList = frame.blockList;
    const int partList = frame.partList;
    const int hasParts = frame.hasParts;
    const int acrossTiles = frame.acrossTiles;
    const int tipPart = frame.tipPart;
    constant Plane* planes = frame.planes;

#include "filters.metal"

    int start, across, along;

    int at(int line, int i) { return sampleA(start + line * along + i * across); }

    // The rounded mean of |f| over the first and the last line.
    int second(int i) {
        int p = abs(at(0, i - 1) - 2 * at(0, i) + at(0, i + 1));
        int q = abs(at(3, i - 1) - 2 * at(3, i) + at(3, i + 1));
        return (p + q + 1) >> 1;
    }

    int bend(int d, int near, int direction) {
        int sum = 1;
        for (int line = 0; line < 4; line += 3) {
            sum += abs((1 - d) * at(line, near) + d * at(line, near + direction)
                - at(line, near + d * direction));
        }
        return sum >> 1;
    }

    int chooseWidth(int maxP, int maxQ, int qThr, int sideThr) {
        if (qThr == 0 || sideThr == 0) return 0;
        int outer = max(second(-2), second(1));
        if (outer > sideThr) return 0;
        if (maxQ == 1 || outer > sideThr >> 2) return 1;
        int inner = second(-1) + second(0);
        if (inner > qThr * 4) return 1;
        if (outer > sideThr >> 3 || inner > qThr * 3) return 2;
        int end = (sideThr * 3) >> 4;
        if ((maxP > 2 && bend(3, -1, -1) > end) || bend(3, 0, 1) > end) return 2;
        if (maxQ == 3) return 3;
        int previous = 3;
        for (int width = 4; width <= maxQ; width += 2) {
            end = (sideThr * width) >> 4;
            int d = min(width, 7);
            if (inner << 4 > qThr * Q_FIRST[width - 4] || (maxP >= d && bend(d, -1, -1) > end)
                || bend(d, 0, 1) > end) {
                return previous;
            }
            previous = width;
        }
        return maxQ;
    }

    void store(int position, int value) {
        a[position] = ushort(clip(value));
    }

    int combine(int p, int q) { return p != 0 && q != 0 ? (p + q + 1) >> 1 : max(p, q); }

    void main_() {
        Plane plane = planes[planeIndex];
        int2 unit = int2(globalId.xy);
        if (any(greaterThanEqual(unit * 4, int2(plane.width, plane.height)))) return;
        bool vertical = pass == 0;
        uint q = unitAt(planeIndex, unit.x, unit.y);
        if ((q & (vertical ? LEFT_EDGE : TOP_EDGE)) == 0u) return;
        int2 other = unit - (vertical ? int2(1, 0) : int2(0, 1));
        uint p = unitAt(planeIndex, other.x, other.y);

        // Thresholds by quantizer index, as pairs at the start of side[].
        int table = (planeIndex == 0 ? pass : planeIndex + 1) * 1024;
        int qp = table + int(p >> 16) * 2, qq = table + int(q >> 16) * 2;
        int qThr = combine(side[qp], side[qq]);
        int sideThr = combine(side[qp + 1], side[qq + 1]);

        if ((q & (vertical ? LEFT_WEAK : TOP_WEAK)) != 0u) {
            qThr >>= 3;
            sideThr >>= 3;
        }

        int size = 4 << (q >> (vertical ? 3 : 6) & 7u);
        int left = vertical ? plane.width - unit.x * 4 : plane.height - unit.y * 4;
        int reach = planeIndex == 0 ? 16 : 8;
        if (left < reach) size = min(size, reach);
        bool superblockEdge =
            vertical ? (q & TILE_EDGE) != 0u : ((unit.y << plane.ssY) & 15) == 0;
        int maxQ = size == 4 ? 1 : size == 8 ? 3 : planeIndex > 0 ? 4 : size == 16 ? 6 : 8;
        int maxP = superblockEdge ? min(maxQ, planeIndex > 0 ? 2 : 6) : maxQ;

        start = position(planeIndex, unit.x * 4, unit.y * 4);
        across = vertical ? 1 : plane.stride;
        along = vertical ? plane.stride : 1;
        int width = chooseWidth(maxP, maxQ, qThr, sideThr);
        if (width == 0) return;
        int widthP = min(width, maxP), widthQ = min(width, maxQ);
        int limit = qThr * THRESH_MULTS[max(widthP, widthQ) - 1];
        for (int line = 0; line < 4; line++) {
            int p0 = at(line, -1), q0 = at(line, 0);
            int delta = clamp(4 * (at(line, -2) - at(line, 1) + 3 * (q0 - p0)), -limit, limit);
            if ((q & LOSSLESS) == 0u) {
                for (int i = 0; i < widthQ; i++) {
                    int step = round2(delta * W_MULT[widthQ - 1] * (widthQ - i), 11);
                    store(start + line * along + i * across, at(line, i) - step);
                }
            }
            if ((p & LOSSLESS) == 0u) {
                for (int i = 0; i < widthP; i++) {
                    int step = round2(delta * W_MULT[widthP - 1] * (widthP - i), 11);
                    store(start + line * along - (i + 1) * across, at(line, -i - 1) + step);
                }
            }
        }
    }
};

kernel void run(constant Frame& frame [[buffer(0)]],
    device uint* units [[buffer(1)]],
    device ushort* a [[buffer(2)]],
    device ushort* b [[buffer(3)]],
    device ushort* c [[buffer(4)]],
    const device int* side [[buffer(5)]],
    const device int* tables [[buffer(6)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    uint2 groupId = group + firstGroup;
    Shader shader{frame, units, a, b, c, side, tables, push, groupId, index, groupId * size + inside};
    shader.main_();
}
