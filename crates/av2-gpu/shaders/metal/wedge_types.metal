// The wedge mask process, section 7.13.3.27.

// Direction, first offset, change of the offset, and number of wedges of each angle.
constexpr constant int4 WEDGES[20] = {
    int4(4, 0, 5, 4), int4(4, -1, 4, 4), int4(4, -2, 4, 4), int4(2, -2, 4, 4),
    int4(2, -4, 4, 4), int4(0, -4, 4, 3), int4(-2, -4, 4, 4), int4(-2, -2, 4, 4),
    int4(-4, -2, 4, 4), int4(-4, -1, 4, 4), int4(-4, 0, 3, 4), int4(-4, 1, 3, 4),
    int4(-4, 2, 3, 4), int4(-2, 2, 3, 4), int4(-2, 4, 4, 5), int4(0, 4, 4, 5),
    int4(2, 4, 4, 5), int4(2, 2, 5, 4), int4(4, 2, 5, 4), int4(4, 1, 5, 4)};
constexpr constant int3 WEDGE_STEPS[20] = {
    int3(1, 0, 3), int3(1, 0, 4), int3(1, 0, 4), int3(1, 0, 4), int3(0, -1, 4),
    int3(0, -1, 3), int3(0, -1, 4), int3(-1, 0, 4), int3(-1, 0, 4), int3(-1, 0, 4),
    int3(-1, 0, 3), int3(-1, 0, 3), int3(-1, 0, 3), int3(-1, 0, 3), int3(0, 1, 3),
    int3(0, 1, 3), int3(0, 1, 3), int3(1, 0, 3), int3(1, 0, 3), int3(1, 0, 3)};
constexpr constant int WEDGE_WEIGHTS[32] = {8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14,
    14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16};

struct Wedge {
    int2 direction;
    int2 center;
    int sharpness;
};
