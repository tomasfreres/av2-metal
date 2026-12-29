    int round2(int v, int shift) { return (v + (1 << shift >> 1)) >> shift; }
    int round2Signed(int v, int shift) { return v < 0 ? -round2(-v, shift) : round2(v, shift); }
    int2 round2Signed(int2 v, int2 shift) {
        return int2(round2Signed(v.x, shift.x), round2Signed(v.y, shift.y));
    }
