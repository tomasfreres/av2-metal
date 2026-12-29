#include "prelude.metal"
#include "filters_types.metal"
#include "units_types.metal"

// Writes what each 4x4 unit needs to know about the blocks that cover it. A workgroup handles
// one entry of a list.

constexpr constant int KIND = C0;
constexpr constant int TRANSFORMS = 0;
constexpr constant int BLOCKS = 1;
constexpr constant int PARTS = 2;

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
    // As four words and not as a vector: dispatches that run at the same time write different
    // components, and Metal can write the whole vector for one of them.
    device uint* raw;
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

    void main_() {
        // `planeIndex` is the first entry here, and `pass` the plane of a list of transforms.
        int entry = planeIndex + int(groupId.x);
        int at = KIND == TRANSFORMS ? transformLists[pass] + entry * 2
            : KIND == BLOCKS ? blockList + entry * 4 : partList + entry * 5;
        int2 first = int2(lists[at] & 0xffffu, lists[at] >> 16);
        uint word = lists[at + 1];
        int plane = KIND == TRANSFORMS ? pass : int(word >> 16);
        int2 size = KIND == TRANSFORMS ? (int2(1) << int2(word & 7u, word >> 3 & 7u)) >> 2
                                        : int2(word & 0xffu, word >> 8 & 0xffu);
        int2 end = min(first + size, int2(planes[plane].width, planes[plane].height) >> 2);
        size = end - first;
        if (size.x <= 0) return;
        for (int i = int(localIndex); i < size.x * size.y; i += 64) {
            int2 unit = first + int2(i % size.x, i / size.x);
            int to = planes[plane].unitOffset + unit.y * planes[plane].unitStride + unit.x;
            device uint* words = raw + to * 4;
            if (KIND == TRANSFORMS) {
                words[0] = word;
            } else if (KIND == BLOCKS) {
                words[1] = lists[at + 2];
                words[2] = lists[at + 3];
            } else {
                // In 4x4 luma units.
                int2 start = int2(lists[at + 2] & 0xffffu, lists[at + 2] >> 16);
                int2 stepLog2 = int2(lists[at + 3] & 0xffu, lists[at + 3] >> 8);
                int2 luma = unit << int2(planes[plane].ssX, planes[plane].ssY);
                uint2 part = uint2(start + ((luma - start) >> stepLog2 << stepLog2)) & 0xffu;
                words[2] = lists[at + 4] | part.y << 8 | part.x << 16;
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
    const device uint* lists [[buffer(7)]],
    device uint* raw [[buffer(8)]],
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
