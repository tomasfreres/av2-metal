/* av2.h: C API for the av2-vulkan decoder, modeled on the dav1d API.
 *
 * Feed a length-delimited AV2 stream (OBUs with leb128 size prefixes) to
 * av2_send_data() in chunks of any size, and take decoded pictures from
 * av2_get_picture() in output order. Sending NULL (or 0 bytes) flushes the
 * decoder, as at the end of a stream.
 *
 * Pictures borrow the decoder's memory: release them with av2_picture_unref().
 * All functions must be called from the same thread; the decoder is not
 * thread-safe.
 *
 * Build with: cargo build --release -p av2-ffi
 * Produces av2.dll / libav2.so (cdylib) and libav2.a / av2.lib (staticlib).
 */
#ifndef AV2_H
#define AV2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Av2Decoder Av2Decoder;

/* Pixel layouts, with the values dav1d uses for the same layouts. */
enum {
    AV2_PIXEL_LAYOUT_I400 = 1,
    AV2_PIXEL_LAYOUT_I420 = 2,
    AV2_PIXEL_LAYOUT_I422 = 3,
    AV2_PIXEL_LAYOUT_I444 = 4,
};

/* Return codes. */
enum {
    AV2_OK = 0,     /* av2_get_picture: a picture is ready */
    AV2_EAGAIN = 1, /* av2_get_picture: no picture ready, send more data */
    AV2_ERROR = -1, /* every function: see av2_last_error() */
};

/* A decoded picture. Samples are 16-bit, one per array element of data[], even
 * for 8-bit streams (the value then fits in a byte). data[p] points into memory
 * owned by the decoder until av2_picture_unref(). */
typedef struct Av2Picture {
    void *data[3];              /* plane data, NULL chroma for monochrome */
    ptrdiff_t stride[3];       /* row stride in samples (16-bit units); bytes = 2*stride */
    int width, height;          /* visible size in luma samples */
    int coded_width, coded_height; /* coded luma size; the planes are this large */
    int bpc;                    /* bits per sample: 8 or 10 */
    int layout;                 /* AV2_PIXEL_LAYOUT_* */
    uint64_t order_hint;        /* reserved, currently 0 */
    void *internal;             /* owned by the library */
} Av2Picture;

/* Settings for av2_decoder_open(). Pass NULL for the defaults. */
typedef struct Av2Settings {
    int use_gpu;                /* 0: CPU. 1 (default): GPU when a Vulkan 1.3 device
                                   (macOS: Metal 3) is available, else CPU. 2: GPU only. */
    const char *gpu_name;       /* only use a GPU whose name contains this string;
                                   NULL accepts any device (like AV2_GPU) */
} Av2Settings;

/* Opens a decoder. Returns AV2_OK and stores it in *out, or AV2_ERROR. */
int av2_decoder_open(Av2Decoder **out, const Av2Settings *settings);

/* Feeds stream bytes. data NULL or size 0 flushes (end of stream).
 * Returns AV2_OK or AV2_ERROR. */
int av2_send_data(Av2Decoder *dec, const uint8_t *data, size_t size);

/* Takes the next picture in output order into *out. Returns AV2_OK, AV2_EAGAIN
 * when more input is needed, or AV2_ERROR. */
int av2_get_picture(Av2Decoder *dec, Av2Picture *out);

/* Releases a picture from av2_get_picture(). */
void av2_picture_unref(Av2Picture *pic);

/* Closes and frees a decoder. Taken pictures stay valid until unref'd. */
void av2_decoder_close(Av2Decoder *dec);

/* The error of the last failed call, or NULL. Valid until the next call. */
const char *av2_last_error(Av2Decoder *dec);

/* The library version string. */
const char *av2_version(void);

#ifdef __cplusplus
}
#endif

#endif /* AV2_H */
