#include "prelude.metal"
#include "filters_types.metal"

// Constrained directional enhancement filter, AV2 specification section 7.18.
// An invocation filters all planes of an 8x8 luma block from A to B. Blocks that stay as they are
// are copied, so that B needs no copy of the whole frame before.

constexpr constant int DIV_TABLE[9] = {0, 840, 420, 280, 210, 168, 140, 120, 105};
// (column, row) of the taps.
constexpr constant int2 DIRECTIONS[16] = {
    int2(1, -1), int2(2, -2), int2(1, 0), int2(2, -1),
    int2(1, 0), int2(2, 0), int2(1, 0), int2(2, 1),
    int2(1, 1), int2(2, 2), int2(0, 1), int2(1, 2),
    int2(0, 1), int2(0, 2), int2(0, 1), int2(-1, 2)};
constexpr constant int DIRECTIONS_422[8] = {7, 0, 2, 4, 5, 6, 6, 6};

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

    // Returns the direction and the variance.
    int2 findDirection(int2 origin) {
        int partial[8][15];
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 15; j++) partial[i][j] = 0;
        for (int i = 0; i < 8; i++) {
            for (int j = 0; j < 8; j++) {
                int x = (sampleA(position(0, origin.x + j, origin.y + i)) >> (bitDepth - 8)) - 128;
                partial[0][i + j] += x;
                partial[1][i + (j >> 1)] += x;
                partial[2][i] += x;
                partial[3][3 + i - (j >> 1)] += x;
                partial[4][7 + i - j] += x;
                partial[5][3 - (i >> 1) + j] += x;
                partial[6][j] += x;
                partial[7][(i >> 1) + j] += x;
            }
        }
        int cost[8];
        for (int i = 0; i < 8; i++) {
            int sum = 0;
            if ((i & 3) == 2) {
                for (int j = 0; j < 8; j++) sum += partial[i][j] * partial[i][j];
                sum *= DIV_TABLE[8];
            } else if ((i & 3) == 0) {
                for (int j = 0; j < 7; j++) {
                    int p = partial[i][j], q = partial[i][14 - j];
                    sum += (p * p + q * q) * DIV_TABLE[j + 1];
                }
                sum += partial[i][7] * partial[i][7] * DIV_TABLE[8];
            } else {
                for (int j = 3; j < 8; j++) sum += partial[i][j] * partial[i][j];
                sum *= DIV_TABLE[8];
                for (int j = 0; j < 3; j++) {
                    int p = partial[i][j], q = partial[i][10 - j];
                    sum += (p * p + q * q) * DIV_TABLE[2 * j + 2];
                }
            }
            cost[i] = sum;
        }
        int best = 0;
        for (int i = 1; i < 8; i++)
            if (cost[i] > cost[best]) best = i;
        return int2(best, (cost[best] - cost[(best + 4) & 7]) >> 10);
    }

    int constrain(int diff, int threshold, int shift) {
        if (threshold == 0) return 0;
        int size = abs(diff);
        return clamp(threshold - (size >> shift), 0, size) * signOf(diff);
    }

    int planeId;
    int4 region;
    int center, low, high;

    int taps(int2 at, int direction, int k, int strength, int shift) {
        int2 offset = DIRECTIONS[(direction & 7) * 2 + k];
        int sum = 0;
        for (int side = -1; side <= 1; side += 2) {
            int2 from = at + side * offset;
            if (from.x >= region.x && from.x < region.y && from.y >= region.z && from.y < region.w) {
                int value = sampleA(position(planeId, from.x, from.y));
                sum += constrain(value - center, strength, shift);
                low = min(low, value);
                high = max(high, value);
            }
        }
        return sum;
    }

    int shiftFor(int damping, int strength) {
        return strength == 0 ? 0 : max(damping - findMSB(strength), 0);
    }

    int filterSample(int2 at, int direction, int primary, int secondary, int damping) {
        center = sampleA(position(planeId, at.x, at.y));
        low = high = center;
        int2 weights = (primary >> (bitDepth - 8) & 1) == 0 ? int2(4, 2) : int2(3, 3);
        int shiftP = shiftFor(damping, primary), shiftS = shiftFor(damping, secondary);
        int sum = 0;
        // Taps without strength add nothing. Leaving them out of the range changes nothing
        // either: the other taps alone move the sample by at most 3/4 of their difference.
        if (primary != 0) {
            for (int k = 0; k < 2; k++) sum += weights[k] * taps(at, direction, k, primary, shiftP);
        }
        if (secondary != 0) {
            for (int k = 0; k < 2; k++) {
                sum += (2 - k) * taps(at, direction + 6, k, secondary, shiftS);
                sum += (2 - k) * taps(at, direction + 2, k, secondary, shiftS);
            }
        }
        return clamp(center + ((8 + sum - int(sum < 0)) >> 4), low, high);
    }

    bool lossless(int plane, int2 block) {
        int2 ss = int2(planes[plane].ssX, planes[plane].ssY);
        int2 unit = block * 2 >> ss, last = (block * 2 + 1) >> ss;
        for (int y = unit.y; y <= last.y; y++)
            for (int x = unit.x; x <= last.x; x++)
                if ((unitAt(plane, x, y) & LOSSLESS) != 0u) return true;
        return false;
    }

    // Copies a plane of the block to B.
    void pass_(int plane, int2 block) {
        int2 ss = int2(planes[plane].ssX, planes[plane].ssY);
        int2 origin = block * 8 >> ss, size = int2(8) >> ss;
        int at = position(plane, origin.x, origin.y);
        for (int y = 0; y < size.y; y++, at += planes[plane].stride) {
            for (int x = 0; x < size.x; x += 4) {
                *(device packed_ushort4*)(b + at + x) = *(device packed_ushort4*)(a + at + x);
            }
        }
    }

    void main_() {
        int2 block = int2(globalId.xy);
        if (any(greaterThanEqual(block * 2, int2(miCols, miRows)))) return;
        int cell = cellAt(block.x * 8, block.y * 8);
        int index = side[cell + CELL_CDEF];
        int planeCount = planeIndex;
        if (index < 0 || lossless(0, block)) {
            for (int plane = 0; plane < planeCount; plane++) pass_(plane, block);
            return;
        }
        int all = cdefStrengths + index * 4;
        // The direction only matters for the primary strengths.
        int2 found = int2(0);
        if (side[all] != 0 || (planeCount > 1 && side[all + 2] != 0)) {
            found = findDirection(block * 8);
        }
        for (planeId = 0; planeId < planeCount; planeId++) {
            if (planeId == 1 && lossless(1, block)) {
                for (int plane = 1; plane < planeCount; plane++) pass_(plane, block);
                return;
            }
            int strengths = all + (planeId > 0 ? 2 : 0);
            int primary = side[strengths] << (bitDepth - 8);
            int secondary = side[strengths + 1] << (bitDepth - 8);
            int2 ss = int2(planes[planeId].ssX, planes[planeId].ssY);
            int direction = found.x;
            if (primary == 0) direction = 0;
            else if (planeId > 0 && ss.x == 1 && ss.y == 0) direction = DIRECTIONS_422[direction];
            if (planeId == 0) {
                int log2 = min(findMSB(max(found.y >> 6, 1)), 12);
                primary = found.y != 0 ? (primary * (4 + log2) + 8) >> 4 : 0;
            }
            if (primary == 0 && secondary == 0) {
                pass_(planeId, block);
                continue;
            }
            int damping = cdefDamping + bitDepth - 8 - (planeId > 0 ? 1 : 0);
            region = bounds(cell + CELL_REGION) >> int4(ss.xx, ss.yy);
            int2 origin = block * 8 >> ss, size = int2(8) >> ss;
            for (int y = 0; y < size.y; y++) {
                for (int x = 0; x < size.x; x += 2) {
                    int2 at = origin + int2(x, y);
                    int first = filterSample(at, direction, primary, secondary, damping);
                    int next =
                        filterSample(at + int2(1, 0), direction, primary, secondary, damping);
                    int to = position(planeId, at.x, at.y);
                    b[to] = ushort(first);
                    b[to + 1] = ushort(next);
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
