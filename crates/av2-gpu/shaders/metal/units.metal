#include "prelude.metal"
#include "filters_types.metal"
#include "units_types.metal"

// Makes the words of units[] from raw[]: finds the edges for the deblocking filter, AV2
// specification sections 7.17.2 to 7.17.4, and those of the TIP process, section 7.16.

constexpr constant uint POSITION = 0xffff00u;

struct Shader {
    constant Frame& frame;
    // One word for each 4x4 unit of luma and of chroma, see units.comp.
    device uint* units;
    device ushort* a;
    device ushort* b;
    device ushort* c;
    const device int* side;
    const device int* tables;
    // The lists: transform blocks of luma and of chroma, blocks, areas with parts.
    const device uint* lists;
    // For each unit of luma and then of chroma: its transform block, its block, the part of the
    // block. The first and the last are a size and a position, see TxInfo and SubPu.
    device uint4* raw;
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

    // filt_max_size(): the part of a block limits the size of the transform. All are log2.
    uint limitSize(uint tx, uint part, bool txEdge, bool partEdge) {
        if (tx < part || !partEdge) return tx;
        return !txEdge && (tx == 3u || (tx == 4u && part == 4u)) ? tx - 1u : part;
    }

    // The bits for the edge between two units, for the left edge: whether there is one, log2 of
    // the size minus 2, whether it is weak. `shift` selects the width or the height.
    uint3 edge(uint4 q, uint4 p, int shift) {
        bool txEdge = ((q.x ^ p.x) & POSITION) != 0u;
        bool partEdge = hasParts != 0 && ((q.z ^ p.z) & POSITION) != 0u;
        bool blockEdge = ((q.y ^ p.y) & BLOCK_POSITION) != 0u;
        uint txQ = q.x >> shift & 7u, partQ = q.z >> shift & 7u;
        bool isPart = partEdge && txQ >= partQ && !blockEdge;
        if (!(txEdge && (blockEdge || (q.y & BLOCK_SKIP) == 0u)) && !isPart) return uint3(0);
        uint size = min(limitSize(txQ, partQ, txEdge, partEdge),
                        limitSize(p.x >> shift & 7u, p.z >> shift & 7u, txEdge, partEdge));
        return uint3(1u, size - 2u, uint(!txEdge));
    }

    void main_() {
        Plane plane = planes[planeIndex];
        int2 unit = int2(globalId.xy);
        if (any(greaterThanEqual(unit * 4, int2(plane.width, plane.height)))) return;
        int at = plane.unitOffset + unit.y * plane.unitStride + unit.x;
        int2 luma = unit << int2(plane.ssX, plane.ssY);
        int4 tile = bounds(cellAt(luma.x * 4, luma.y * 4) + CELL_TILE);
        bool2 tileEdge = equal(luma * 4, tile.xz);
        // Whether the left and the top edge can be filtered.
        bool2 filtered = notEqual(unit, int2(0));
        if (acrossTiles == 0) filtered = bool2(filtered.x && !tileEdge.x, filtered.y && !tileEdge.y);
        uint word = tileEdge.x ? TILE_EDGE : 0u;

        if (tipPart != 0) {
            // The whole frame is made of parts of this size, in 4x4 luma units.
            if (filtered.x && luma.x % tipPart == 0) word |= LEFT_EDGE;
            if (filtered.y && luma.y % tipPart == 0) word |= TOP_EDGE;
            int size = findMSB(tipPart);
            units[at] = word | uint(size - plane.ssX) << 3 | uint(size - plane.ssY) << 6;
            return;
        }
        uint4 q = raw[at];
        word |= q.y & ~(BLOCK_POSITION | BLOCK_SKIP | BLOCK_INACTIVE);
        if ((q.x >> 24) != 0u) word |= SKIP;
        if ((q.y & BLOCK_INACTIVE) == 0u) {
            if (filtered.x) {
                uint3 left = edge(q, raw[at - 1], 0);
                word |= left.x * LEFT_EDGE | left.y << 3 | left.z * LEFT_WEAK;
            }
            if (filtered.y) {
                uint3 top = edge(q, raw[at - plane.unitStride], 3);
                word |= top.x * TOP_EDGE | top.y << 6 | top.z * TOP_WEAK;
            }
        }
        units[at] = word;
    }
};

kernel void run(constant Frame& frame [[buffer(0)]],
    device uint* units [[buffer(1)]],
    device ushort* a [[buffer(2)]],
    device ushort* b [[buffer(3)]],
    device ushort* c [[buffer(4)]],
    const device int* side [[buffer(5)]],
    const device int* tables [[buffer(6)]],
    const device uint* lists [[buffer(7)]],
    device uint4* raw [[buffer(8)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    uint2 groupId = group + firstGroup;
    Shader shader{frame, units, a, b, c, side, tables, lists, raw, push, groupId, index, groupId * size + inside};
    shader.main_();
}
