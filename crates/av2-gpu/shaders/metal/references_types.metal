// Reference frames, which are read through their addresses.

struct ReferencePlane {
    int width, height, stride, offset;
};
// Mirrors `Reference` in src/inter.rs.
struct Reference {
    const device ushort* samples;
    int2 scale;   // of width and height, times 1 << 14
    int distance;  // FrameDistance
    int unused[3];
    ReferencePlane planes[3];
};
