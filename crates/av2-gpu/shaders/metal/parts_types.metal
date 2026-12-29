// The input and output of the shaders for inter prediction, which handle one part of a block
// in each workgroup.

// The following mirror the types with the same names in src/inter.rs.
struct Part {
    uint flags;
    uint position;      // x | y << 16, in luma samples
    uint size;          // width | height << 8 | filter << 16 | wedge << 24
    uint areaPosition;  // x | y << 16
    uint areaSize;      // width | height << 16
    uint references;    // first | second << 8
    int weight;
    uint warp;          // position of the first of two warps
    int4 mvs;          // x and y of the first, then of the second reference
};
struct Warp {
    int params[6];
    int hasShear;
    int unused;
    int4 shear;   // alpha, beta, gamma, delta
    int4 limits;  // least x, y, greatest x, y of the motion
};
struct Plane {
    int width, height, stride, offset;
};

// Positions in tables[], see table_data() in src/inter.rs.
constexpr constant int SUBPEL_FILTERS = 0;
constexpr constant int WARPED_FILTERS = SUBPEL_FILTERS + 6 * 16 * 8;
constexpr constant int EXT_WARPED_FILTERS = WARPED_FILTERS + 449 * 8;

// Bits of Part.flags, as in av2_decoder::plan::part_flags.
constexpr constant uint LUMA = 1u << 0, CHROMA = 1u << 1;
constexpr constant uint COMPOUND = 1u << 2, CHROMA_COMPOUND = 1u << 3;
constexpr constant uint IN_TIP = 1u << 4, BUILD_TIP = 1u << 5;
constexpr constant uint REFINE = 1u << 6, SEARCH = 1u << 7, FLOW = 1u << 8;
constexpr constant uint LIMIT_CHROMA = 1u << 9;
constexpr constant uint ALLOW_CENTER = 1u << 10, FAVOR_INSIDE = 1u << 11;
constexpr constant uint WARP = 1u << 12;  // and the next one for the second reference
constexpr constant uint WEDGE = 1u << 14, DIFFERENCE = 1u << 15, INVERSE = 1u << 16;
constexpr constant uint STORE = 1u << 17;

constexpr constant int SHARP = 2;
constexpr constant int UNSCALED = 1 << 14;

struct Push {
    uint firstPart;
    int bitDepth;
    int2 subsampling;
    int planeCount;
    int flowThreshold;  // the least difference for optical flow in TIP blocks
    Plane planes[3];
};
