#include "prelude.metal"
#include "filters_types.metal"

// Cross component sample offset, AV2 specification section 7.19. An invocation
// adds offsets to a 4x4 unit of B, based on the luma samples of A.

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

    Plane plane;
    int4 region;

    int score(int x, int y, int center) {
        int diff = sampleA(position(0, clamp(x, region.x, region.y - 1),
            clamp(y, region.z, region.w - 1))) - center;
        if (diff > plane.ccsoStep && plane.ccsoClassifier == 0) return 2;
        return int(diff >= -plane.ccsoStep);
    }

    int filterSample(int x, int y, int value) {
        int lumaX = x << plane.ssX, lumaY = y << plane.ssY;
        int center = sampleA(position(0, lumaX, lumaY));
        int index = (center >> plane.ccsoBandShift) * 9;
        if (plane.ccsoBandOnly == 0) {
            index += score(lumaX + plane.ccsoDx, lumaY + plane.ccsoDy, center) * 3;
            index += score(lumaX - plane.ccsoDx, lumaY - plane.ccsoDy, center);
        }
        return clip(value + side[plane.ccsoOffsets + index]);
    }

    void main_() {
        plane = planes[planeIndex];
        int2 unit = int2(globalId.xy);
        if (any(greaterThanEqual(unit * 4, int2(plane.width, plane.height)))) return;
        int cell = cellAt(unit.x * 4 << plane.ssX, unit.y * 4 << plane.ssY);
        if ((side[cell + CELL_FLAGS] >> planeIndex & 1) == 0) return;
        if ((unitAt(planeIndex, unit.x, unit.y) & LOSSLESS) != 0u) return;
        region = bounds(cell + CELL_REGION);
        for (int y = unit.y * 4; y < unit.y * 4 + 4; y++) {
            for (int x = unit.x * 4; x < unit.x * 4 + 4; x++) {
                int at = position(planeIndex, x, y);
                b[at] = ushort(filterSample(x, y, b[at]));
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
