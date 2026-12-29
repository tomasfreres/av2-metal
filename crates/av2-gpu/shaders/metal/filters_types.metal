// Mirrors PlaneInfo in src/filters.rs.
struct Plane {
    int width, height, stride;
    int offset;       // first sample in the sample buffers
    int ssX, ssY;
    int unitOffset;   // first entry in units[]
    int unitStride;
    int lrUnitSize;
    int lrUnits;      // in side[]
    int lrUnitCols;
    int lrFilters;    // in side[]
    int lrFilterCount;
    int ccsoStep;
    int ccsoDy, ccsoDx;
    int ccsoClassifier;
    int ccsoBandShift;
    int ccsoBandOnly;
    int ccsoOffsets;  // in side[]
};

constexpr constant uint LEFT_EDGE = 1u;
constexpr constant uint TOP_EDGE = 2u;
constexpr constant uint TILE_EDGE = 4u;
constexpr constant uint LOSSLESS = 1u << 9;
constexpr constant uint SKIP = 1u << 10;
// The edge is only between parts that were predicted on their own.
constexpr constant uint LEFT_WEAK = 1u << 11;
constexpr constant uint TOP_WEAK = 1u << 12;

// Entries of a cell, which is a 64x64 luma area.
constexpr constant int CELL_SIZE = 10;
constexpr constant int CELL_TILE = 0;    // x0, x1, y0, y1 of the tile; ends are exclusive
constexpr constant int CELL_REGION = 4;  // the same for the area that filters can read
constexpr constant int CELL_CDEF = 8;    // index of the strengths, or -1
constexpr constant int CELL_FLAGS = 9;   // CCSO for planes 0 to 2, then GDF, then whether the cell is a copy

// Mirrors FrameInfo in src/filters.rs.
struct Frame {
    int bitDepth;
    int miRows, miCols;
    int cellCols;
    int cells;            // the following are positions in side[]
    int cdefStrengths;
    int subclasses;
    int classBias;
    int cdefDamping;
    int lumaFilter;       // cfl_ds_filter_index
    int pcWienerSet;
    int gdf;              // index of the quantizer range, or -1
    int gdfReference;     // index of the distance to the references, 0 for intra frames
    int gdfPixScale;
    // For units.comp and rasterize.comp.
    int transformLists[2];  // the following are positions in lists[]
    int blockList;
    int partList;
    int hasParts;           // allow_df_sub_pu
    int acrossTiles;
    int tipPart;            // zero, or the size of the parts of a frame that is all TIP
    Plane planes[3];
};

struct Push {
    int planeIndex;
    int pass;
};
