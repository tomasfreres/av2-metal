// Declarations for the shaders that make the words of the 4x4 units from lists of blocks.

// The low bits of the position of a block, which differ between blocks that touch.
constexpr constant uint BLOCK_POSITION = 0x7dffu;
constexpr constant uint BLOCK_SKIP = 1u << 30;      // only the edges of the block itself are filtered
constexpr constant uint BLOCK_INACTIVE = 1u << 31;  // no edges are filtered
