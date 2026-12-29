    int cellAt(int x, int y) {
        return cells + ((y >> 6) * cellCols + (x >> 6)) * CELL_SIZE;
    }

    int4 bounds(int at) {
        return int4(side[at], side[at + 1], side[at + 2], side[at + 3]);
    }

    uint unitAt(int plane, int x, int y) {
        return units[planes[plane].unitOffset + y * planes[plane].unitStride + x];
    }

    int sampleA(int at) { return a[at]; }
    int sampleB(int at) { return b[at]; }
    int position(int plane, int x, int y) {
        return planes[plane].offset + y * planes[plane].stride + x;
    }

    int round2(int x, int n) { return n == 0 ? x : (x + (1 << (n - 1))) >> n; }
    int round2Signed(int x, int n) { return x < 0 ? -round2(-x, n) : round2(x, n); }
    int clip(int x) { return clamp(x, 0, (1 << bitDepth) - 1); }
