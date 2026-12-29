    Wedge findWedge(int index, int2 size) {
        int angle = 0;
        while (index >= WEDGE_STEPS[angle].z) index -= WEDGE_STEPS[angle++].z;
        int2 offset = WEDGES[angle].zw + index * WEDGE_STEPS[angle].xy;
        int sharpness = size.x <= 16 && size.y <= 16 ? 2 : 1;
        return Wedge{WEDGES[angle].xy, (offset * size) >> 3, sharpness};
    }

    // The weight of the first prediction, in units of 1/64, at a luma position in the block.
    int wedgeWeight(Wedge wedge, int2 at) {
        int2 d = (2 * (at - wedge.center) + 1) * wedge.direction;
        int distance_ = clamp((d.x + d.y) * wedge.sharpness, -31, 31);
        int weight = WEDGE_WEIGHTS[abs(distance_)];
        return 4 * (distance_ >= 0 ? weight : 16 - weight);
    }

    // The mean for a sample of a plane.
    int wedgeWeight(Wedge wedge, int2 at, int2 ss) {
        int sum = 0;
        for (int dy = 0; dy <= ss.y; dy++)
            for (int dx = 0; dx <= ss.x; dx++) sum += wedgeWeight(wedge, (at << ss) + int2(dx, dy));
        int shift = ss.x + ss.y;
        return (sum + (1 << shift >> 1)) >> shift;
    }
