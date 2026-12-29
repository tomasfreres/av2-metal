// What the shaders use of GLSL and Metal does not have. The shaders here do the same as those
// with the same names in the directory above, and both must be changed together.
//
// `Shader` has the variables that are global in GLSL. The host defines the macros C0, C1 and so
// on, which are the specialization constants of Vulkan.
#include <metal_stdlib>
using namespace metal;

// Adds to a variable in threadgroup memory that the other invocations only access before or
// after a barrier.
#define ADD(to, value) \
    atomic_fetch_add_explicit( \
        (threadgroup atomic_int*)&(to), int(value), memory_order_relaxed)

inline void barrier() { threadgroup_barrier(mem_flags::mem_threadgroup); }

// The index of the highest bit, or -1 for zero. Never used with negative values.
inline int findMSB(int v) { return 31 - int(clz(uint(v))); }
inline int findMSB(uint v) { return 31 - int(clz(v)); }
inline int signOf(int v) { return int(v > 0) - int(v < 0); }
inline int bitfieldExtract(int v, int offset, int bits) {
    return extract_bits(v, uint(offset), uint(bits));
}

inline int2 clamp(int2 v, int low, int high) { return clamp(v, int2(low), int2(high)); }
inline int4 clamp(int4 v, int low, int high) { return clamp(v, int4(low), int4(high)); }

template <typename T> inline auto lessThan(T a, T b) { return a < b; }
template <typename T> inline auto lessThanEqual(T a, T b) { return a <= b; }
template <typename T> inline auto greaterThan(T a, T b) { return a > b; }
template <typename T> inline auto greaterThanEqual(T a, T b) { return a >= b; }
template <typename T> inline auto equal(T a, T b) { return a == b; }
template <typename T> inline auto notEqual(T a, T b) { return a != b; }
