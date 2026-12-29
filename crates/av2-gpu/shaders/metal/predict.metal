#include "prelude.metal"
#include "references_types.metal"
#include "wedge_types.metal"

// Intra prediction and reconstruction, AV2 specification sections 7.13 and
// 7.14. A workgroup handles transform blocks one after the other: it predicts the block from its
// neighbours and adds the residual. For inter blocks, whose prediction is already in
// the frame, it changes the prediction or adds the residual.
// The blocks of a dispatch do not depend on each other. The shader for Vulkan can also handle
// all blocks in one dispatch, where each waits until the blocks it reads are complete. Metal
// does not promise that a threadgroup makes progress while another one waits.

// Mirrors `Block` in src/predict.rs.
struct Block {
    uint position;     // x | y << 16, in samples of the plane
    uint info;         // see the masks below
    uint beyond;       // decoded samples above right | below left << 16
    uint direction;    // angle | line << 16 | line above << 20
    uint edgeFilter;   // count | strength << 8 for above, << 16 for left
    // CFL alpha * 32, the MHCCP direction, or the DIP mode. COPY: one plus the index in
    // bawps[] if it adapts the samples.
    int alpha;
    uint superblockTop;
    uint tileRight, tileBottom;
    uint rawResidual;  // first value in raw[] if it is used
    // PALETTE: position in maps[] and distance of rows. BAWP: index in bawps[].
    // COPY: position of the source in units of 1/16 sample.
    // INTERINTRA: interintra_mode, or WedgeIndex | WEDGE | WedgeSign << 17; and the
    // size of the block in luma samples, width | height << 16.
    uint map, mapStride;
    uint colors[4];
};
// How to find the block adaptive weights. Pairs are for luma and the plane of the block.
struct Bawp {
    int2 at[2];         // position of the block
    int2 reference[2];  // position of its prediction in the reference
    int2 size[2];
    int scale;           // zero to derive it
    int referenceIndex;  // negative for the frame itself
    int haveAbove, haveLeft;
};
struct Plane {
    int width, height, stride, offset;
};

// Positions in tables[], see table_data() in src/predict.rs.
constexpr constant int DERIVATIVES = 0;
constexpr constant int INTERPOLATION = DERIVATIVES + 90;
constexpr constant int DIP_WEIGHTS = INTERPOLATION + 32 * 4;
constexpr constant int INTERINTRA_WEIGHTS = DIP_WEIGHTS + 6 * 64 * 11;

// Kinds of prediction.
constexpr constant uint DC = 0, PAETH = 1, SMOOTH = 2, SMOOTH_V = 3, SMOOTH_H = 4, DIRECTIONAL = 5, DIP = 6,
           PALETTE = 7, CFL_EXPLICIT = 8, CFL_DERIVED = 9, CFL_MULTI = 10,
           INTER = 11, BAWP = 12, COPY = 13;
// Bits of Block.info after log2 of width and height (3 bits each), the plane
// (2 bits) and the kind (4 bits).
constexpr constant uint HAVE_ABOVE = 1u << 12, HAVE_LEFT = 1u << 13;
constexpr constant uint RESIDUAL = 1u << 14, RAW_RESIDUAL = 1u << 15;
constexpr constant uint IBP = 1u << 16;       // DC and directional
constexpr constant uint CORNER = 1u << 17;    // filter the corner
constexpr constant uint SECOND = 1u << 18;    // average with the prediction from the nearest line
constexpr constant uint TRANSPOSE = 1u << 19; // DIP
constexpr constant uint INTERINTRA = 1u << 20;
constexpr constant uint WEDGE = 1u << 16;     // in Block.map
constexpr constant uint AWAITED = 1u << 31;   // in waitLists[]: other runs wait for the block

// Edges, from index -EDGE_START on. Sets 0 and 1 are above and left. Sets 2 and
// 3 are the nearest line for SECOND, or space for the edge filter.
constexpr constant int EDGE_START = 8;
constexpr constant int EDGE_SIZE = 144;

constexpr constant int IBP_WEIGHTS[5][16] = {
    {96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {86, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {77, 90, 102, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {71, 78, 86, 92, 100, 107, 114, 121, 0, 0, 0, 0, 0, 0, 0, 0},
    {68, 72, 76, 79, 83, 87, 90, 94, 98, 102, 106, 109, 113, 117, 121, 124}};

// Of divisionScale(), solve() and filterEdge()
constexpr constant int DIVISION_W[8] = {214, 153, 113, 86, 67, 53, 43, 35};
constexpr constant int DIVISION_O[8] = {4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466};
constexpr constant int DIVISION_B[8] = {12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782};
constexpr constant int SOLVE_AT[9] = {0, 1, 2, 1, 3, 4, 2, 4, 5};
constexpr constant int EDGE_KERNEL[4][3] = {{16, 0, 0}, {8, 4, 0}, {6, 5, 0}, {4, 4, 2}};

struct Push {
    uint firstBlock;
    int bitDepth;
    int ssX, ssY;
    int lumaFilter;
    int runCount;
    Plane planes[3];
};

struct Shared {
    int edges[4 * EDGE_SIZE];
    int lumaAbove[64];
    int lumaLeft[64];
    int sums[9];
    int count;  // of references, or the DC prediction of chroma from luma
    int small[64];  // DIP
    int average;
    int alpha;
    int params[3];
};

struct Shader {
    const device Block* blocks;
    // Two 16-bit samples or residuals per word, in the layout of the planes.
    device ushort* samples;
    const device short* residuals;
    const device int* raw;
    const device uint* maps;
    const device int* tables;
    const device Bawp* bawps;
    const device Reference* references;
    // For each run and the end: its first block. Then for each block and the end: its index in
    // blocks[], perhaps with AWAITED, and where its list of blocks to wait for starts. Then the
    // lists, without the blocks of the same run.
    const device uint* waitLists;
    constant Push& push;
    threadgroup Shared& shared_;
    uint2 groupId;
    uint localIndex;
    uint2 globalId;

    const uint firstBlock = push.firstBlock;
    const int bitDepth = push.bitDepth;
    const int ssX = push.ssX;
    const int ssY = push.ssY;
    const int lumaFilter = push.lumaFilter;
    const int runCount = push.runCount;
    constant Plane* planes = push.planes;
    threadgroup int (&edges)[4 * EDGE_SIZE] = shared_.edges;
    threadgroup int (&lumaAbove)[64] = shared_.lumaAbove;
    threadgroup int (&lumaLeft)[64] = shared_.lumaLeft;
    threadgroup int (&sums)[9] = shared_.sums;
    threadgroup int (&count) = shared_.count;
    threadgroup int (&small)[64] = shared_.small;
    threadgroup int (&average) = shared_.average;
    threadgroup int (&alpha) = shared_.alpha;
    threadgroup int (&params)[3] = shared_.params;

#include "wedge.metal"

    Block block;
    Plane plane;
    int planeIndex, x0, y0, w, h, log2W, log2H;
    uint kind;
    bool haveAbove, haveLeft;

    bool has(uint flag) { return (block.info & flag) != 0u; }

    int edgeIndex(int set, int i) { return set * EDGE_SIZE + EDGE_START + i; }
    int edge(int set, int i) { return edges[edgeIndex(set, i)]; }

    int round2(int v, int shift) { return (v + (1 << shift >> 1)) >> shift; }
    int round2Signed(int v, int shift) { return v < 0 ? -round2(-v, shift) : round2(v, shift); }
    int maxSample() { return (1 << bitDepth) - 1; }

    int divLut(int i) { return ((1 << 17) / (128 + i) + 1) >> 1; }

    int mantissa(int v) {
        int n = findMSB(v), rest = v - (1 << n);
        return n > 7 ? round2(rest, n - 7) : rest << (7 - n);
    }

    int approxDivide(int num, int den) {
        return round2(num * divLut(mantissa(den)), findMSB(den) + 9);
    }

    int resolveDivision(int n, int d, int shift) {
        int size = abs(n);
        int shiftAdd = findMSB(d) - findMSB(size) - shift;
        int limit = (2 << shift) - 1;
        int shift0 = 16 + shiftAdd;
        int result = shiftAdd > 1 ? 0
            : shift0 >= 0 ? (divLut(mantissa(d)) * (mantissa(size) + 128)) >> shift0 : limit;
        return min(result, limit) * signOf(n);
    }

    int sampleAt(int index, int x, int y) {
        int at = planes[index].offset + y * planes[index].stride + x;
        return samples[at];
    }

    int near(int x, int y) { return sampleAt(planeIndex, x, y); }

    // The prediction edge before filtering; `side` is 0 for above, 1 for left.
    int edgeSample(int side, int i, int line, int lineAbove) {
        int half_ = 1 << (bitDepth - 1);
        int top = y0 - 1 - lineAbove, side_ = x0 - 1 - line;
        if (haveAbove && haveLeft) {
            if (side == 0) {
                if (i < 0) return near(x0 + i, top);
                int limit = min(plane.width - 1, x0 + w + int(block.beyond & 0xffffu) - 1);
                return near(min(limit, x0 + i), top);
            }
            if (i < 0) return near(side_, y0 - min(-i, 1 + lineAbove));
            int limit = min(plane.height - 1, y0 + h + int(block.beyond >> 16) - 1);
            return near(side_, min(limit, y0 + i));
        }
        if (haveAbove) {
            if (side == 1 || i < 0) return near(x0, top);
            int limit = min(plane.width - 1, x0 + w + int(block.beyond & 0xffffu) - 1);
            return near(min(limit, x0 + i), top);
        }
        if (haveLeft) {
            if (side == 0 || i < 0) return near(side_, y0);
            int limit = min(plane.height - 1, y0 + h + int(block.beyond >> 16) - 1);
            return near(side_, min(limit, y0 + i));
        }
        return i < 0 ? half_ : side == 0 ? half_ - 1 : half_ + 1;
    }

    // The luma sample for a chroma sample, times 8. `center` is its luma position;
    // positions before `low` are not used.
    int downsample(int2 center, int2 low) {
        int kind = lumaFilter % 3;
        if (ssX == 0) {
            int2 at = max(center, low);
            return 8 * sampleAt(0, at.x, at.y);
        }
        int sum = 0;
        for (int dy = ssY == 0 ? 0 : -1; dy <= ssY; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                int weight;
                if (ssY == 0) {
                    weight = kind == 0 ? (dx < 0 ? 0 : 4) : kind == 1 ? (dx == 0 ? 4 : 2)
                        : (dx == 0 ? 8 : 0);
                } else if (kind == 0) {
                    weight = dy < 0 || dx < 0 ? 0 : 2;
                } else if (kind == 1) {
                    weight = dy < 0 ? 0 : dx == 0 ? 2 : 1;
                } else {
                    weight = dx == 0 && dy == 0 ? 4 : dx == 0 || dy == 0 ? 1 : 0;
                }
                if (weight != 0) {
                    int2 at = max(center + int2(dx, dy), low);
                    sum += weight * sampleAt(0, at.x, at.y);
                }
            }
        }
        return sum;
    }

    // ----- Chroma from luma with one factor -----

    int cflAbove(int i) {
        if (x0 >= plane.width) return 1 << (bitDepth - 1);
        i = min(i, plane.width - 1 - x0);
        int2 luma = int2(x0 << ssX, y0 << ssY);
        int first = max(int(block.superblockTop) - 1, 0);
        return downsample(luma + int2(i << ssX, -1 - ssY), int2(luma.x, first));
    }

    int cflLeft(int j) {
        if (y0 >= plane.height) return 1 << (bitDepth - 1);
        j = min(j, plane.height - 1 - y0);
        int2 luma = int2(x0 << ssX, y0 << ssY);
        return downsample(luma + int2(-1 - ssX, j << ssY), int2(0, luma.y));
    }

    // The number of samples above and to the left for deriveAlpha().
    int2 alphaSamples() {
        int2 most = int2(haveAbove, haveLeft) * 8;
        if (haveAbove && haveLeft) {
            most = w > h * 2 ? int2(8, 0) : h > w * 2 ? int2(0, 8) : int2(4);
        }
        return min(most, int2(w, h));
    }

    // Adds what deriveAlpha() needs to sums[1] and the next ones.
    void addAlphaSamples(uint id) {
        int2 n = alphaSamples();
        for (int side = 0; side < 2; side++) {
            if (int(id) >= n[side]) continue;
            int step = (side == 0 ? w : h) / n[side], i = int(id) * step + (step >> 1);
            int x = side == 0 ? lumaAbove[i] : lumaLeft[i], y;
            if (side == 0) {
                y = x0 < plane.width ? near(min(x0 + i, plane.width - 1), y0 - 1)
                                     : 1 << (bitDepth - 1);
            } else {
                y = near(x0 - 1, min(y0 + i, plane.height - 1));
            }
            ADD(sums[1], x);
            ADD(sums[2], y);
            ADD(sums[3], x * y);
            ADD(sums[4], x * x);
        }
    }

    int deriveAlpha() {
        int2 count = alphaSamples();
        int n = count.x + count.y, sumX = sums[1], sumY = sums[2];
        if (n == 0) return 0;
        int der = sums[4] - sumX * sumX / n;
        int nor = sums[3] - sumX * sumY / n;
        return der == 0 || nor == 0 ? 0 : resolveDivision(nor, der, 8);
    }

    int cflDetail(int x, int y) {
        int2 luma = int2((x0 + x) << ssX, (y0 + y) << ssY);
        int2 low = int2(x == 0 || (luma.x & 63) == 0 ? luma.x : 0,
            y == 0 || (luma.y & 63) == 0 ? luma.y : 0);
        return round2Signed(alpha * (downsample(luma, low) - average), 11);
    }

    // ----- Chroma from luma with several terms (MHCCP) -----

    int refAbove, refLeft, refWidth, refHeight;

    void setReference() {
        refAbove = haveAbove ? 2 : 0;
        refLeft = haveLeft ? 2 : 0;
        int beyondX = w << ssX <= 4 || !haveAbove ? 0 : int(block.beyond & 0xffffu);
        int beyondY = h << ssY <= 4 || !haveLeft ? 0 : int(block.beyond >> 16);
        int right = min(int(block.tileRight), (x0 + w + beyondX) << ssX);
        int bottom = min(int(block.tileBottom), (y0 + h + beyondY) << ssY);
        refWidth = min((refLeft << ssX) + right - (x0 << ssX), 128) >> ssX;
        refHeight = min((refAbove << ssY) + bottom - (y0 << ssY), 128) >> ssY;
    }

    int refLuma(int i, int j) {
        int2 luma = int2((x0 + j - refLeft) << ssX, (y0 + i - refAbove) << ssY);
        int limit = max(int(block.superblockTop) - 1, 0);
        int2 low = int2(j == 0 ? luma.x : 0, max(limit, i == 0 ? luma.y : 0));
        return downsample(luma, low) >> 3;
    }

    int3 terms(int i, int j) {
        int center = refLuma(i, j);
        int first = block.alpha == 0 ? center
            : block.alpha == 1 ? refLuma(max(i - 1, 0), j) : refLuma(i, max(j - 1, 0));
        return int3(first, round2(center * center, bitDepth), 1 << (bitDepth - 1));
    }

    int mulFixed(int a, int b, int shift) {
        int need = max(findMSB(uint(abs(a))) + findMSB(uint(abs(b))) + 2 - 29, 0);
        int first = need >> 1;
        int product = (a >> first) * (b >> (need - first));
        shift -= need;
        return shift <= 0 ? product : shift >= 30 ? 0 : round2Signed(product, shift);
    }

    void addReference(int i, int j) {
        int3 t = terms(i, j);
        int row = max(y0 + i - refAbove, max((int(block.superblockTop) >> ssY) - 1, 0));
        int target = near(x0 + j - refLeft, row);
        ADD(sums[0], t.x * t.x);
        ADD(sums[1], t.x * t.y);
        ADD(sums[2], t.x * t.z);
        ADD(sums[3], t.y * t.y);
        ADD(sums[4], t.y * t.z);
        ADD(sums[5], t.z * t.z);
        ADD(sums[6], t.x * target);
        ADD(sums[7], t.y * target);
        ADD(sums[8], t.z * target);
        ADD(count, 1);
    }

    void divisionScale(int denominator, thread int& scale, thread int& shift) {
        shift = findMSB(denominator);
        int rounded = shift <= 14 ? denominator << (14 - shift) : round2(denominator, shift - 14);
        int diff = clamp(rounded, 1, 32767) & 16383;
        int index = diff >> 11;
        int rest = diff - DIVISION_O[index];
        scale = (((DIVISION_W[index] * ((rest * rest) >> 14)) >> 8) - (rest >> 1) + DIVISION_B[index]) << 2;
    }

    int normalize_(int v, int shift) { return shift > 0 ? v << shift : v >> -shift; }

    void solve() {
        if (count == 0) {
            params[0] = params[1] = 0;
            params[2] = 1 << 16;
            return;
        }
        int shift = 22 - 2 * bitDepth - (count > 1 ? findMSB(count - 1) + 1 : 0);
        int c[3][4];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) c[i][j] = normalize_(sums[SOLVE_AT[i * 3 + j]], shift);
            c[i][i] += 2 << (bitDepth - 8);
            c[i][3] = normalize_(sums[6 + i], shift);
        }
        for (int i = 0; i < 3; i++) {
            int scale, scaleShift;
            divisionScale(max(abs(c[i][i]), 1), scale, scaleShift);
            for (int j = i + 1; j < 4; j++) c[i][j] = mulFixed(c[i][j], scale, scaleShift);
            for (int j = i + 1; j < 3; j++) {
                int factor = c[j][i];
                for (int k = i + 1; k < 4; k++) c[j][k] -= mulFixed(factor, c[i][k], 16);
            }
        }
        int p2 = c[2][3];
        int p1 = c[1][3] - mulFixed(c[1][2], p2, 16);
        int p0 = c[0][3] - mulFixed(c[0][1], p1, 16) - mulFixed(c[0][2], p2, 16);
        params[0] = p0;
        params[1] = p1;
        params[2] = p2;
    }

    // ----- DC -----

    // Chroma from luma skips samples of long edges.
    int dcStep(int size) { return kind >= CFL_EXPLICIT && size > 32 ? 2 : 1; }

    // Adds the samples of the edges to `count`.
    void addEdges(uint id) {
        int i = int(id), sum = 0;
        if (haveAbove && i < w && i % dcStep(w) == 0) sum += edge(0, i);
        if (haveLeft && i < h && i % dcStep(h) == 0) sum += edge(1, i);
        ADD(count, sum);
    }

    // The average of the edges from their sum in `count`.
    int dcAverage() {
        int step = dcStep(w), stepLeft = dcStep(h);
        if (haveAbove && haveLeft) {
            return min(approxDivide(count, w / step + h / stepLeft), maxSample());
        }
        if (!haveAbove && !haveLeft) return 1 << (bitDepth - 1);
        int log2 = haveAbove ? log2W - (step - 1) : log2H - (stepLeft - 1);
        return round2(count, log2);
    }

    int dcSample(int x, int y) {
        int value = average;
        if (!has(IBP)) return value;
        if (haveAbove && y < h >> 2 && x >= (w < h && haveLeft ? w >> 2 : 0)) {
            int s = IBP_WEIGHTS[log2H - 2][y];
            value = round2(edge(0, x) * (128 - s) + value * s, 7);
        }
        if (haveLeft && x < w >> 2 && y >= (w >= h && haveAbove ? h >> 2 : 0)) {
            int s = IBP_WEIGHTS[log2W - 2][x];
            value = round2(edge(1, y) * (128 - s) + value * s, 7);
        }
        return value;
    }

    // ----- Other modes -----

    int paethSample(int x, int y) {
        int above = edge(0, x), left = edge(1, y), corner = edge(0, -1);
        int base = above + left - corner;
        int dLeft = abs(base - left), dAbove = abs(base - above), dCorner = abs(base - corner);
        if (dLeft <= dAbove && dLeft <= dCorner) return left;
        return dAbove <= dCorner ? above : corner;
    }

    int smoothSample(int x, int y) {
        int below = edge(1, h), right = edge(0, w), top = edge(0, x), side = edge(1, y);
        int scale = (log2W + log2H - 2) >> 2;
        int horz = right + round2((side - right) * (w - 1 - x), log2W);
        int vert = below + round2((top - below) * (h - 1 - y), log2H);
        horz += round2((side - horz) * (32 >> min((x << 1) >> scale, 6)), 6);
        vert += round2((top - vert) * (32 >> min((y << 1) >> scale, 6)), 6);
        return kind == SMOOTH_H ? horz : kind == SMOOTH_V ? vert : round2(vert + horz, 1);
    }

    int dipFeature(int i) {
        if (i == 0) return edge(0, -1);
        // Averages of a quarter of each edge, and of the quarter after its end.
        int set = i <= 4 || i == 9 ? 0 : 1;
        int part = i <= 4 ? i - 1 : i <= 8 ? i - 5 : 4;
        if (has(TRANSPOSE)) set = 1 - set;
        int size = (set == 0 ? w : h) >> 2;
        int sum = size >> 1;
        for (int j = 0; j < size; j++) sum += edge(set, part * size + j);
        return sum / size;
    }

    int blend(int a, int b, int k, int n) { return ((n - 1 - k) * a + (k + 1) * b) / n; }

    int dipWide(int i, int x) {
        int upX = max(w >> 3, 1), upY = max(h >> 3, 1), downX = max(8 / w, 1), downY = max(8 / h, 1);
        int j = x / upX;
        int start = j == 0 ? edge(1, (i + 1) * upY - 1) : small[i * downY * 8 + (j - 1) * downX];
        return blend(start, small[i * downY * 8 + j * downX], x % upX, upX);
    }

    int dipSample(int x, int y) {
        int upY = max(h >> 3, 1);
        int i = y / upY;
        int start = i == 0 ? edge(0, x) : dipWide(i - 1, x);
        return blend(start, dipWide(i, x), y % upY, upY);
    }

    int slope(int angle) { return tables[DERIVATIVES + angle]; }

    // The sample at a position with 6 fractional bits. The filter for luma has four
    // taps and repeats the ends of the edge.
    int interpolate(int set, int idx, int offset, int first, int last) {
        int base = (idx >> 6) + offset;
        int shift = (idx >> 1) & 31;
        if (planeIndex > 0) {
            return round2(edge(set, base) * (32 - shift) + edge(set, base + 1) * shift, 5);
        }
        int sum = 0;
        for (int t = 0; t < 4; t++) {
            sum += tables[INTERPOLATION + shift * 4 + t] * edge(set, clamp(base + t - 1, first, last));
        }
        return clamp(round2(sum, 7), 0, maxSample());
    }

    int singleDirectional(int set, int x, int y, int angle, int line) {
        if (angle == 90) return edge(set, x);
        if (angle == 180) return edge(set + 1, y);
        int maxBase = w + h - 1 + 2 * line;
        if (angle < 90 || angle > 180) {
            bool steep = angle < 90;
            int idx = steep ? (y + 1 + line) * slope(angle) : (x + 1 + line) * slope(270 - angle);
            int offset = steep ? x : y;
            if (!steep) set++;
            if ((idx >> 6) + offset < maxBase + (planeIndex == 0 ? 1 : 0)) {
                return interpolate(set, idx, offset, -(1 + line), maxBase);
            }
            return edge(set, maxBase);
        }
        int idx = (x << 6) - (y + 1 + line) * slope(180 - angle);
        if (idx >> 6 >= -(1 + line)) return interpolate(set, idx, 0, -(1 + line), w - 1);
        idx = (y << 6) - (x + 1 + line) * slope(angle - 90);
        return interpolate(set + 1, idx, 0, -(1 + line), h - 1);
    }

    int directionalSample(int x, int y) {
        int angle = int(block.direction & 0xffffu), line = int(block.direction >> 16 & 15u);
        int value = singleDirectional(0, x, y, angle, line);
        if (has(SECOND)) return (value + singleDirectional(2, x, y, angle, 0) + 1) >> 1;
        if (!has(IBP)) return value;
        bool steep = angle < 90;
        int other = singleDirectional(0, x, y, steep ? angle + 180 : angle - 180, line);
        int row = y >> (h >> 5), col = x >> (w >> 5);
        if (!steep) {
            int t = row;
            row = col;
            col = t;
        }
        int rise = slope(90 - max(steep ? angle : 270 - angle, 39)) * (col + 1);
        int divisor = ((row + 1) << 6) + rise;
        int s = round2(rise * divLut(mantissa(divisor)), findMSB(divisor) + 2);
        return round2(value * s + other * (128 - s), 7);
    }

    void filterEdge(uint id, int from, int to, uint setting) {
        int count_ = int(setting & 0xffu), strength = int(setting >> 8);
        for (int i = int(id) - 1; i < EDGE_SIZE - EDGE_START; i += 64) {
            int value = edge(from, i);
            int last = count_ - 2;
            if (strength > 0 && i >= 0 && i <= last) {
                value = EDGE_KERNEL[strength][0] * value + 8;
                for (int d = 1; d <= 2; d++) {
                    value += EDGE_KERNEL[strength][d]
                        * (edge(from, max(i - d, -1)) + edge(from, min(i + d, last)));
                }
                value >>= 4;
            }
            edges[edgeIndex(to, i)] = value;
        }
    }

    int paletteSample(int x, int y) {
        uint at = block.map + uint(y) * block.mapStride + uint(x);
        uint index = maps[at >> 2] >> ((at & 3u) * 8u) & 0xffu;
        return int(block.colors[index >> 1] >> ((index & 1u) * 16u) & 0xffffu);
    }

    // ----- Changes of inter prediction -----

    int bawpAlpha, bawpBeta;

    // The product of values that are not negative, divided by a power of two.
    int mulShift(int a, int b, int shift) {
        uint low = uint(a) * uint(b), high = mulhi(uint(a), uint(b));
        return int(shift == 0 ? low : high << (32 - shift) | low >> shift);
    }

    // A sample near the prediction of a block.
    int bawpReference(int reference, int index, int2 p) {
        if (reference < 0) {
            p = clamp(p, int2(0), int2(planes[index].width, planes[index].height) - 1);
            return sampleAt(index, p.x, p.y);
        }
        ReferencePlane plane_ = references[reference].planes[index];
        p = clamp(p, int2(0), int2(plane_.width, plane_.height) - 1);
        int i = plane_.offset + p.y * plane_.stride + p.x;
        return references[reference].samples[i];
    }

    // The first part of section 7.13.3.25; `alpha` is zero to derive it. Set 0 is luma.
    void bawpModel(Bawp bawp, int set, thread int& alpha, thread int& beta) {
        int index = set == 0 ? 0 : planeIndex;
        int2 at = bawp.at[set], end = int2(planes[index].width, planes[index].height) - at;
        int2 size = min(min(bawp.size[set], end), int2(index == 0 ? 16 : 8));
        if (size.x == 12) size.x = 8;
        if (size.y == 12) size.y = 8;
        int2 count = size * int2(bawp.haveAbove, bawp.haveLeft);
        if (count.x > 0 && count.y > 0) {
            int least = min(size.x, size.y);
            count = least == 16 ? int2(16)
                : least > 4 ? int2(8)
                : max(size.x, size.y) < 16 ? int2(4)
                : size.x == 16 ? int2(16, 0) : int2(0, 16);
        }
        int n = count.x + count.y;
        int sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
        for (int side = 0; side < 2; side++) {
            if (count[side] == 0) continue;
            int step_ = size[side] / count[side];
            for (int i = step_ >> 1; i < size[side]; i += step_) {
                int2 d = side == 0 ? int2(i, -1) : int2(-1, i);
                int x = bawpReference(bawp.referenceIndex, index, bawp.reference[set] + d);
                int y = sampleAt(index, at.x + d.x, at.y + d.y);
                sumX += x; sumY += y; sumXY += x * y; sumXX += x * x;
            }
        }
        if (n == 0) {
            // Chroma does not use the factor of luma here.
            if (alpha == 0 || set > 0) alpha = 256;
            beta = -128;
            return;
        }
        // The number of samples is a power of two.
        int log2 = findMSB(n);
        if (alpha == 0) {
            int covariance = sumXY - mulShift(sumX, sumY, log2);
            int variance = sumXX - mulShift(sumX, sumX, log2);
            if (covariance != 0 && variance > 0) alpha = resolveDivision(covariance, variance, 8);
            if (alpha == 0) alpha = 256;
        }
        beta = ((sumY << 8) - sumX * alpha) / n;
    }

    // The combination of inter prediction with a value from intra prediction.
    int blendIntra(int intra, int x, int y) {
        int weight = 32;
        uint mode = block.map;
        if ((mode & WEDGE) != 0u) {
            int2 size = int2(block.mapStride & 0xffffu, block.mapStride >> 16);
            int2 ss = planeIndex > 0 ? int2(ssX, ssY) : int2(0);
            weight = wedgeWeight(findWedge(int(mode & 0xffu), size), int2(x, y), ss);
            if ((mode >> 17 & 1u) != 0u) weight = 64 - weight;
        } else if (mode != 0u) {
            int at = mode == 1u ? y : mode == 2u ? x : min(x, y);
            weight = tables[INTERINTRA_WEIGHTS + at * (128 / max(w, h))];
        }
        return round2(weight * intra + (64 - weight) * near(x0 + x, y0 + y), 6);
    }

    int adapt(int value) { return clamp((value * bawpAlpha + bawpBeta) >> 8, 0, maxSample()); }

    // Intra block copy, with a bilinear filter.
    int copySample(int x, int y) {
        int2 position = int2(block.map, block.mapStride) + int2(x, y) * 16;
        int2 at = position >> 4, part = position & 15, end = int2(plane.width, plane.height) - 1;
        int2 first = clamp(at, int2(0), end), second = clamp(at + 1, int2(0), end);
        int value = near(first.x, first.y);
        if (any(part != int2(0))) {
            int above = value * (16 - part.x) + near(second.x, first.y) * part.x;
            int below = near(first.x, second.y) * (16 - part.x) + near(second.x, second.y) * part.x;
            // The filter has factors of 8, and the first pass drops 3 bits.
            value = round2(above * (16 - part.y) + below * part.y, 8);
        }
        return block.alpha > 0 ? adapt(value) : value;
    }

    int predictSample(int x, int y) {
        if (kind == BAWP) return adapt(near(x0 + x, y0 + y));
        if (kind == COPY) return copySample(x, y);
        if (kind == DC) return dcSample(x, y);
        if (kind == DIRECTIONAL) return directionalSample(x, y);
        if (kind == PAETH) return paethSample(x, y);
        if (kind <= SMOOTH_H) return smoothSample(x, y);
        if (kind == DIP) return dipSample(x, y);
        if (kind == PALETTE) return paletteSample(x, y);
        if (kind == CFL_MULTI) {
            int3 t = terms(refAbove + y, refLeft + x);
            int sum = mulFixed(params[0], t.x, 16) + mulFixed(params[1], t.y, 16)
                + mulFixed(params[2], t.z, 16);
            return clamp(sum, 0, maxSample());
        }
        return clamp(count + cflDetail(x, y), 0, maxSample());
    }

    int residualAt(int x, int y) {
        if (has(RAW_RESIDUAL)) {
            int codedW = min(w, 32), codedH = min(h, 32);
            return raw[block.rawResidual + uint((y * codedH / h) * codedW + x * codedW / w)];
        }
        if (!has(RESIDUAL)) return 0;
        int at = plane.offset + (y0 + y) * plane.stride + x0 + x;
        return residuals[at];
    }

    // The position of a pair of samples in the block.
    int2 pairPosition(int item) {
        return int2((item & ((w >> 1) - 1)) * 2, item >> (log2W - 1));
    }

    void storePair(int2 at, int2 values) {
        values = clamp(values, 0, maxSample());
        int i = plane.offset + (y0 + at.y) * plane.stride + x0 + at.x;
        samples[i] = ushort(values.x);
        samples[i + 1] = ushort(values.y);
    }

    // Handles `block`.
    void reconstruct(uint id) {
        log2W = int(block.info & 7u);
        log2H = int(block.info >> 3 & 7u);
        w = 1 << log2W;
        h = 1 << log2H;
        planeIndex = int(block.info >> 6 & 3u);
        kind = block.info >> 8 & 15u;
        plane = planes[planeIndex];
        x0 = int(block.position & 0xffffu);
        y0 = int(block.position >> 16);
        haveAbove = has(HAVE_ABOVE);
        haveLeft = has(HAVE_LEFT);
        int line = int(block.direction >> 16 & 15u), lineAbove = int(block.direction >> 20 & 15u);
        if (kind == INTER) {
            // Nothing but the sum with the residual. This is most of the blocks of many frames.
            for (int item = int(id); item < (w * h >> 1); item += 64) {
                int2 at = pairPosition(item);
                storePair(at, int2(near(x0 + at.x, y0 + at.y) + residualAt(at.x, at.y),
                    near(x0 + at.x + 1, y0 + at.y) + residualAt(at.x + 1, at.y)));
            }
            return;
        }
        if (kind == CFL_MULTI) setReference();

        // 1. Edges
        if (kind < INTER && kind != PALETTE && kind != CFL_MULTI) {
            for (int i = int(id) - 4; i < w + h + 8; i += 64) {
                for (int side = 0; side < 2; side++) {
                    if (i < -1 - line) continue;
                    edges[edgeIndex(side, i)] = edgeSample(side, i, line, lineAbove);
                    if (has(SECOND)) edges[edgeIndex(2 + side, i)] = edgeSample(side, i, 0, 0);
                }
            }
        }
        if (id < 9) sums[id] = 0;
        if (id == 0) count = 0;
        barrier();

        // 2. What the samples have in common
        if (kind == DIRECTIONAL && block.edgeFilter != 0u) {
            if (id == 0 && has(CORNER)) {
                int corner = round2(edge(1, 0) * 5 + edge(0, -1) * 6 + edge(0, 0) * 5, 4);
                edges[edgeIndex(0, -1)] = corner;
                edges[edgeIndex(1, -1)] = corner;
            }
            barrier();
            filterEdge(id, 0, 2, block.edgeFilter & 0xffffu);
            filterEdge(id, 1, 3, block.edgeFilter >> 16);
            barrier();
            filterEdge(id, 2, 0, 0u);
            filterEdge(id, 3, 1, 0u);
        } else if (kind == DC) {
            addEdges(id);
            barrier();
            if (id == 0) average = dcAverage();
        } else if (kind == DIP) {
            // Invocations first share the features, then the 8x8 prediction.
            if (id < 11) lumaAbove[id] = dipFeature(int(id));
            barrier();
            int sum = 0;
            int weights = DIP_WEIGHTS + (block.alpha * 64 + int(id)) * 11;
            for (int i = 0; i < 11; i++) sum += tables[weights + i] * lumaAbove[i];
            uint at = has(TRANSPOSE) ? (id & 7u) * 8u + (id >> 3) : id;
            small[at] = clamp(round2(sum, 10), 0, maxSample());
        } else if (kind == CFL_EXPLICIT || kind == CFL_DERIVED) {
            int i = int(id);
            if (haveAbove && i < w) {
                int value = cflAbove(i);
                if (w <= 32 || (i & 1) == 0) ADD(sums[0], value);
                lumaAbove[i] = value >> 3;
            }
            if (haveLeft && i < h) {
                int value = cflLeft(i);
                if (h <= 32 || (i & 1) == 0) ADD(sums[0], value);
                lumaLeft[i] = value >> 3;
            }
            addEdges(id);
            barrier();
            if (kind == CFL_DERIVED) {
                addAlphaSamples(id);
                barrier();
            }
            if (id == 0) {
                int n = (haveAbove ? min(w, 32) : 0) + (haveLeft ? min(h, 32) : 0);
                average = n == 0 ? 8 << (bitDepth - 1)
                    : min(approxDivide(sums[0], n), (8 << bitDepth) - 1);
                alpha = kind == CFL_DERIVED ? deriveAlpha() : block.alpha;
                count = dcAverage();
            }
        } else if (kind == CFL_MULTI) {
            // The rows above, then the columns to the left.
            for (int i = 1; i < min(refAbove, refHeight - 1); i++)
                for (int j = 1 + int(id); j < refWidth - 1; j += 64) addReference(i, j);
            for (int i = max(refAbove, 1) + int(id); i < refHeight - 1; i += 64)
                for (int j = 1; j < min(refLeft, refWidth - 1); j++) addReference(i, j);
            barrier();
            if (id == 0) solve();
        }
        barrier();

        if (kind == BAWP) {
            Bawp bawp = bawps[block.map];
            bawpAlpha = bawp.scale;
            bawpModel(bawp, 0, bawpAlpha, bawpBeta);
            if (planeIndex > 0) bawpModel(bawp, 1, bawpAlpha, bawpBeta);
        } else if (kind == COPY && block.alpha > 0) {
            bawpAlpha = 0;
            bawpModel(bawps[block.alpha - 1], 0, bawpAlpha, bawpBeta);
        }

        // 3. Samples, in pairs
        for (int item = int(id); item < (w * h >> 1); item += 64) {
            int2 at = pairPosition(item), values;
            // The code for one sample is long enough.
            for (int i = 0; i < 2; i++) {
                int value = predictSample(at.x + i, at.y);
                if (has(INTERINTRA)) value = blendIntra(value, at.x + i, at.y);
                values[i] = value + residualAt(at.x + i, at.y);
            }
            storePair(at, values);
        }
    }

    void main_() {
        uint id = localIndex;
        uint entry = waitLists[uint(runCount) + 1 + 2 * (firstBlock + groupId.x)];
        block = blocks[entry & ~AWAITED];
        reconstruct(id);
    }
};

kernel void run(const device Block* blocks [[buffer(0)]],
    device ushort* samples [[buffer(1)]],
    const device short* residuals [[buffer(2)]],
    const device int* raw [[buffer(3)]],
    const device uint* maps [[buffer(4)]],
    const device int* tables [[buffer(5)]],
    const device Bawp* bawps [[buffer(6)]],
    const device Reference* references [[buffer(7)]],
    const device uint* waitLists [[buffer(8)]],
    constant Push& push [[buffer(28)]],
    constant uint2& firstGroup [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 inside [[thread_position_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]],
    uint index [[thread_index_in_threadgroup]]) {
    threadgroup Shared shared_;
    uint2 groupId = group + firstGroup;
    Shader shader{blocks, samples, residuals, raw, maps, tables, bawps, references, waitLists, push, shared_, groupId, index, groupId * size + inside};
    shader.main_();
}
