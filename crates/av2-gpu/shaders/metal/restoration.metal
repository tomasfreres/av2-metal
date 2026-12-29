#include "prelude.metal"
#include "filters_types.metal"

// Loop restoration and the guided detail filter, AV2 specification section
// 7.20. An invocation handles the area of a 4x4 luma unit in one plane, from B
// (and A across stripe borders) to C.
//
// A workgroup covers 32x32 luma samples. Its rows start 8 samples above a multiple of
// 32, so that they all belong to one stripe.

// Whether this is for planes with chroma, and with the guided detail filter.
constexpr constant bool CHROMA = C0;
constexpr constant bool GDF = C1;
// Whether the filters can read the same area in each whole workgroup. Then the samples
// are read from shared memory.
constexpr constant bool WINDOW = C2;

// Positions in tables[], see table_data() in src/filters.rs.
constexpr constant int PC_WIENER_FILTERS = 0;
constexpr constant int PC_WIENER_LUT_TO_CLASS = PC_WIENER_FILTERS + 4 * 64 * 13;
constexpr constant int PC_WIENER_SUB_CLASSIFY = PC_WIENER_LUT_TO_CLASS + 4096;
// Pairs: the limit, then three weights with 10 bits each.
constexpr constant int GDF_WEIGHTS = PC_WIENER_SUB_CLASSIFY + 4 * 256;
constexpr constant int GDF_BIAS = GDF_WEIGHTS + 6 * 6 * 22 * 4 * 2;
constexpr constant int GDF_INTRA_ERROR = GDF_BIAS + 6 * 6 * 3;
constexpr constant int GDF_INTER_ERROR = GDF_INTRA_ERROR + 6 * 4096;

constexpr constant int NONE = 0, PC_WIENER = 1, WIENER_NONSEP = 2;

// (column, row) of one of the two taps that share a coefficient.
constexpr constant int2 LUMA_TAPS[16] = {
    int2(0, 1), int2(1, 0), int2(0, 2), int2(2, 0),
    int2(1, 1), int2(1, -1), int2(1, 2), int2(-1, 2),
    int2(2, 1), int2(-2, 1), int2(0, 3), int2(3, 0),
    int2(0, 4), int2(4, 0), int2(3, 3), int2(-3, 3)};
constexpr constant int2 CHROMA_TAPS[6] = {
    int2(0, 1), int2(1, 0), int2(1, 1), int2(1, -1), int2(0, 2), int2(2, 0)};
constexpr constant int2 GDF_TAPS[18] = {
    int2(0, 6), int2(0, 5), int2(0, 4), int2(0, 3), int2(1, 2), int2(0, 2),
    int2(-1, 2), int2(2, 1), int2(1, 1), int2(0, 1), int2(-1, 1), int2(-2, 1),
    int2(6, 0), int2(5, 0), int2(4, 0), int2(3, 0), int2(2, 0), int2(1, 0)};

// How far the filters reach.
constexpr constant int REACH = CHROMA ? 2 : GDF ? 6 : 4;
constexpr constant int MAX_WINDOW = 32 + 2 * 6, MAX_LUMA_WINDOW = 32 + 2 * 2;

struct Shared {
    // The results of source() and lumaSource() for the workgroup and what is around it.
    ushort window[MAX_WINDOW * MAX_WINDOW];
    ushort lumaWindow[MAX_LUMA_WINDOW * MAX_LUMA_WINDOW];
    uint needed;
};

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
    threadgroup Shared& shared_;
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
    threadgroup ushort (&window)[MAX_WINDOW * MAX_WINDOW] = shared_.window;
    threadgroup ushort (&lumaWindow)[MAX_LUMA_WINDOW * MAX_LUMA_WINDOW] = shared_.lumaWindow;
    threadgroup uint (&needed) = shared_.needed;

#include "filters.metal"

    int2 windowStart;

    int stripe;    // unclippedStripeStartY
    int4 region;  // of luma, ends are inclusive

    // get_source_sample()
    int source(int plane, int x, int y) {
        int ssX = planes[plane].ssX, ssY = planes[plane].ssY;
        x = clamp(x, region.x >> ssX, region.y >> ssX);
        y = clamp(y, region.z >> ssY, region.w >> ssY);
        int first = max(region.z, stripe) >> ssY;
        int last = min(region.w, stripe + 63) >> ssY;
        if (y < first) return sampleA(position(plane, x, max(y, first - 2)));
        if (y > last) return sampleA(position(plane, x, min(y, last + 2)));
        return sampleB(position(plane, x, y));
    }

    int source(int2 at) {
        if (WINDOW) {
            at -= windowStart;
            return window[at.y * MAX_WINDOW + at.x];
        }
        return source(planeIndex, at.x, at.y);
    }

    // get_luma_sample(): luma at the resolution of the chroma planes.
    int loadLuma(int2 at) {
        int ssX = planes[1].ssX, ssY = planes[1].ssY;
        int x = clamp(at.x << ssX, region.x, region.y - ssX);
        int y = clamp(at.y << ssY, 0, miRows * 4 - 1 - ssY);
        int kind = lumaFilter % 3;
        if (ssY == 0 || ssX == 0 || kind == 2) return source(0, x, y);
        if (kind == 1) return (2 * source(0, x, y) + 2 * source(0, x, y + 1)) >> 2;
        return (source(0, x, y) + source(0, x + 1, y) + source(0, x, y + 1)
            + source(0, x + 1, y + 1)) >> 2;
    }

    int lumaSource(int2 at) {
        if (WINDOW) {
            at -= windowStart;
            return lumaWindow[at.y * MAX_LUMA_WINDOW + at.x];
        }
        return loadLuma(at);
    }

    // Loads this invocation's share of a window.
    void loadWindow(int2 size) {
        size += 2 * REACH;
        for (int i = int(localIndex); i < size.x * size.y; i += 64) {
            int2 at = int2(i % size.x, i / size.x);
            int2 from = windowStart + at;
            window[at.y * MAX_WINDOW + at.x] = source(planeIndex, from.x, from.y);
            if (CHROMA) lumaWindow[at.y * MAX_LUMA_WINDOW + at.x] = loadLuma(from);
        }
    }

    // Coefficients are packed four per word.
    int coefficient(int filterAt, int i) {
        return bitfieldExtract(side[filterAt + (i >> 2)], (i & 3) * 8, 8);
    }

    // Of the filter for the unit. The last one of PC_WIENER is that of the center.
    int coefs[18];

    int wienerNonsep(int2 at) {
        int center = source(at);
        int sum = center << 7;
        if (!CHROMA) {
            for (int i = 0; i < 16; i++) {
                int pair = source(at + LUMA_TAPS[i]) + source(at - LUMA_TAPS[i]);
                sum += (pair - 2 * center) * coefs[i];
            }
        } else {
            int luma = lumaSource(at);
            for (int i = 0; i < 6; i++) {
                int2 tap = CHROMA_TAPS[i];
                sum += (source(at + tap) + source(at - tap) - 2 * center) * coefs[i];
                sum += (lumaSource(at + tap) - luma) * coefs[6 + 2 * i];
                sum += (lumaSource(at - tap) - luma) * coefs[7 + 2 * i];
            }
        }
        return clip(round2(sum, 7));
    }

    int pcWiener(int2 at) {
        int center = source(at);
        int sum = center * (128 + coefs[12]);
        for (int i = 0; i < 12; i++)
            sum += (source(at + LUMA_TAPS[i]) + source(at - LUMA_TAPS[i])) * coefs[i];
        return clip(round2(sum, 7));
    }

    int classify(int2 at, int4 tile) {
        int block = at.x & ~63;
        int blockEnd = min(tile.y - 1, block + 63);
        int first = max(max(region.z, stripe), tile.z);
        int last = min(min(region.w, stripe + 63), tile.w - 1);
        int skipped = 0;
        int3 features = int3(0);
        for (int y = at.y - 1; y <= at.y + 4; y++) {
            for (int dx = -1; dx <= 4; dx++) {
                int2 p = int2(min(at.x + dx, blockEnd + 2), y);
                int center = 2 * source(p);
                features += abs(int3(
                    source(p + int2(0, 1)) + source(p - int2(0, 1)),
                    source(p + int2(1, -1)) + source(p - int2(1, -1)),
                    source(p + int2(1, 1)) + source(p - int2(1, 1))) - center);
                uint unit =
                    unitAt(0, clamp(p.x, block, blockEnd) >> 2, clamp(p.y, first, last) >> 2);
                skipped += int((unit & SKIP) != 0u);
            }
        }
        int shift = bitDepth - 8;
        features = (features * int3(3739, 3273, 3074) + (1 << shift >> 1)) >> shift;
        int4 values = int4(0, features);
        int index = 0;
        for (int i = 0; i < 4; i++) {
            int value = values[i] + side[classBias + skipped * 4 + i];
            index = index << 3 | clamp(round2Signed(value, 14), 0, 255) >> 5;
        }
        return tables[PC_WIENER_LUT_TO_CLASS + index];
    }

    // Values that the samples of a 2x2 block share.
    void gdfGradients(int2 at, thread int4& sums, thread int& category) {
        sums = int4(0);
        for (int y = at.y - 1; y < at.y + 3; y++) {
            for (int x = at.x - 1; x < at.x + 3; x++) {
                int2 p = int2(x, y);
                sums += abs(2 * source(p) - int4(
                    source(p - int2(0, 1)) + source(p + int2(0, 1)),
                    source(p - int2(1, 0)) + source(p + int2(1, 0)),
                    source(p - int2(1, 1)) + source(p + int2(1, 1)),
                    source(p - int2(1, -1)) + source(p + int2(1, -1))));
            }
        }
        category = int(sums[0] <= sums[1]) + 2 * int(sums[2] <= sums[3]);
    }

    // The changes to the samples of a 2x2 block, row by row.
    int4 gdfErrors(int2 block, int4 sums, int category) {
        int scale = gdfReference == 0 ? 8 : 5, set = gdfReference * 6 + gdf;
        int center[4];
        int3 index[4];
        for (int i = 0; i < 4; i++) {
            center[i] = source(block + int2(i & 1, i >> 1));
            index[i] = int3(0);
        }
        for (int k = 0; k < 22; k++) {
            int row = GDF_WEIGHTS + ((set * 22 + k) * 4 + category) * 2;
            int alpha = tables[row], packed = tables[row + 1];
            int3 weights = int3(bitfieldExtract(packed, 0, 10), bitfieldExtract(packed, 10, 10),
                bitfieldExtract(packed, 20, 10));
            if (k < 18) {
                for (int i = 0; i < 4; i++) {
                    int2 at = block + int2(i & 1, i >> 1);
                    int2 pair = int2(source(at - GDF_TAPS[k]), source(at + GDF_TAPS[k])) - center[i];
                    pair = clamp(pair << (10 - bitDepth), -alpha, alpha);
                    index[i] += clamp(pair.x + pair.y, -512, 511) * weights;
                }
            } else {
                int3 equal = min(sums[k - 18] >> (bitDepth == 8 ? 2 : 4), alpha) * weights;
                for (int i = 0; i < 4; i++) index[i] += equal;
            }
        }
        int errors = gdfReference == 0 ? GDF_INTRA_ERROR + gdf * 4096
                                       : GDF_INTER_ERROR + ((gdfReference - 1) * 6 + gdf) * 1000;
        int3 bias = int3(tables[GDF_BIAS + set * 3], tables[GDF_BIAS + set * 3 + 1],
            tables[GDF_BIAS + set * 3 + 2]);
        int4 result;
        for (int i = 0; i < 4; i++) {
            int3 scaled = (index[i] + bias) * scale;
            int position = 0;
            for (int j = 0; j < 3; j++) {
                int v = clamp(round2Signed(scaled[j], 15), -scale, scale - 1);
                position = position * scale * 2 + v + scale;
            }
            result[i] = round2Signed(tables[errors + position] * gdfPixScale, 12 - bitDepth);
        }
        return result;
    }

    // The restoration unit of a luma position, for one dimension.
    int unitIndex(int start, int end, int position, int offset, int ss) {
        int size = planes[planeIndex].lrUnitSize;
        int count = max((((end - start) >> ss) + (size >> 1)) / size, 1);
        int index = ((position - start + offset) >> ss) / size;
        return (start >> ss) / size + min(index, count - 1);
    }

    Plane plane;
    int4 tile;
    int filterAt;
    bool useGdf;

    // Finds out how to filter a unit. Returns a type.
    int unitType(int2 unit) {
        int2 luma = unit * 4;
        if ((unitAt(planeIndex, unit.x >> plane.ssX, unit.y >> plane.ssY) & LOSSLESS) != 0u) {
            return NONE;
        }
        // The state of the whole stripe is that of its last rows.
        int flags = side[cellAt(luma.x, min(tile.w - 4, (luma.y + 8) & ~63)) + CELL_FLAGS];
        if ((flags & 16) != 0) return NONE;
        useGdf = GDF && (flags >> 3 & 1) != 0;
        if (plane.lrUnitSize == 0) return NONE;
        int row = unitIndex(tile.z, tile.w, luma.y, 8, plane.ssY);
        int col = unitIndex(tile.x, tile.y, luma.x, 0, plane.ssX);
        int lrUnit = plane.lrUnits + (row * plane.lrUnitCols + col) * 6;
        filterAt = plane.lrFilterCount > 0 ? plane.lrFilters : lrUnit + 1;
        return side[lrUnit];
    }

    void filterUnit(int2 luma, int type) {
        int category = 0;
        if (!CHROMA && (type == PC_WIENER || (type == WIENER_NONSEP && plane.lrFilterCount > 1))) {
            category = classify(luma, tile);
            if (type == WIENER_NONSEP) filterAt += side[subclasses + category] * 5;
        }
        if (type == WIENER_NONSEP) {
            for (int i = 0; i < (CHROMA ? 18 : 16); i++) coefs[i] = coefficient(filterAt, i);
        } else if (type == PC_WIENER) {
            int index = tables[PC_WIENER_SUB_CLASSIFY + pcWienerSet * 256 + category];
            int from = PC_WIENER_FILTERS + (pcWienerSet * 64 + index) * 13;
            for (int i = 0; i < 13; i++) coefs[i] = tables[from + i];
        }

        int2 origin = luma >> int2(plane.ssX, plane.ssY);
        int2 size = int2(4) >> int2(plane.ssX, plane.ssY);
        for (int blockY = 0; blockY < size.y; blockY += 2) {
            for (int blockX = 0; blockX < size.x; blockX += 2) {
                int2 block = origin + int2(blockX, blockY);
                int4 errors = int4(0);
                if (useGdf) {
                    int4 sums;
                    int gdfCategory;
                    gdfGradients(block, sums, gdfCategory);
                    errors = gdfErrors(block, sums, gdfCategory);
                }
                for (int y = 0; y < 2; y++) {
                    int2 result;
                    for (int x = 0; x < 2; x++) {
                        int2 at = block + int2(x, y);
                        int value = !CHROMA && type == PC_WIENER ? pcWiener(at)
                            : type == WIENER_NONSEP ? wienerNonsep(at) : source(at);
                        if (useGdf) value = clip(value + errors[y * 2 + x]);
                        result[x] = value;
                    }
                    int to = position(planeIndex, block.x, block.y + y);
                    c[to] = ushort(result.x);
                    c[to + 1] = ushort(result.y);
                }
            }
        }
    }

    void main_() {
        plane = planes[planeIndex];
        int2 unit = int2(globalId.xy) - int2(0, 2);
        // The other units of the workgroup only help to load the samples.
        int2 inside = clamp(unit, int2(0), int2(miCols, miRows) - 1);
        int2 luma = inside * 4;
        int cell = cellAt(luma.x, luma.y);
        tile = bounds(cell + CELL_TILE);
        region = bounds(cell + CELL_REGION) - int4(0, 1, 0, 1);
        stripe = tile.z + ((luma.y - tile.z + 8) & ~63) - 8;
        useGdf = false;
        int type = all(unit == inside) ? unitType(unit) : NONE;
        bool isActive = type != NONE || useGdf;

        if (WINDOW) {
            int2 ss = int2(plane.ssX, plane.ssY);
            windowStart = ((int2(groupId.xy) * 32 - int2(0, 8)) >> ss) - REACH;
            if (localIndex == 0u) needed = 0u;
            barrier();
            if (isActive) ADD(needed, 1u);
            barrier();
            if (needed != 0u) loadWindow(int2(32) >> ss);
            barrier();
        }
        if (isActive) {
            filterUnit(luma, type);
        } else if (all(unit == inside)) {
            // C has no copy of the frame.
            int2 ss = int2(plane.ssX, plane.ssY), origin = luma >> ss, size = int2(4) >> ss;
            for (int y = 0; y < size.y; y++) {
                int at = position(planeIndex, origin.x, origin.y + y);
                for (int x = 0; x < size.x; x++) c[at + x] = b[at + x];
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
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{frame, units, a, b, c, side, tables, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
