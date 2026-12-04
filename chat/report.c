// (1.21) The log as a QR code, so that a phone photo of the TV is enough to send it: the text is deflated (sdefl, raw
// deflate), written in base45 (two bytes -> three characters of the QR alphanumeric set) after "GL1:", and encoded
// with medium error correction, so any QR reader reads it as plain text. pc/read_report.py turns that text back into
// the log. When the log does not fit, its start (the console and the loading) and as much of its end as fits are
// kept, with a line saying how much was left out. Also QR codes of short texts (the API's address, Settings > API).
#include "report.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SDEFL_IMPLEMENTATION
#include "../third_party/sdefl/sdefl.h"
#include "../third_party/qrcodegen/qrcodegen.h"

static const char B45[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

static size_t base45(const uint8_t* in, size_t n, char* out) {
    size_t o = 0;
    for (size_t i = 0; i + 1 < n; i += 2) {
        uint32_t v = (uint32_t)in[i] * 256 + in[i + 1];
        out[o++] = B45[v % 45];
        out[o++] = B45[(v / 45) % 45];
        out[o++] = B45[v / 2025];
    }
    if (n & 1) {
        uint32_t v = in[n - 1];
        out[o++] = B45[v % 45];
        out[o++] = B45[v / 45];
    }
    out[o] = 0;
    return o;
}

// text -> "GL1:" + base45(deflate(text)) in out (max bytes). Returns its length, 0 if it did not fit.
static size_t pack(const char* text, size_t n, char* out, size_t max) {
    int bound = sdefl_bound((int)n);
    uint8_t* z = malloc(bound);
    struct sdefl* defl = calloc(1, sizeof(struct sdefl));   // (about 1 MB, only while it packs)
    size_t len = 0;
    if (z && defl) {
        int zn = sdeflate(defl, z, text, (int)n, SDEFL_LVL_MAX);
        size_t need = 4 + (size_t)zn / 2 * 3 + 3;
        if (need < max) {
            memcpy(out, "GL1:", 4);
            len = 4 + base45(z, zn, out + 4);
        }
    }
    free(defl);
    free(z);
    return len;
}

// QR alphanumeric capacity with medium error correction, version 40: 3391 characters
#define QR_MAX_CHARS 3391

int report_qr(const char* log, size_t n, size_t whole, uint8_t* qrcode) {
    static char packed[QR_MAX_CHARS + 16];
    static uint8_t temp[qrcodegen_BUFFER_LEN_MAX];
    size_t len = n >= whole ? pack(log, n, packed, QR_MAX_CHARS) : 0;   // (a log given in two parts is never whole)
    if (whole < n) whole = n;
    if (!len) {   // too long: the start plus as much of the end as fits
        size_t head = n < REPORT_HEAD ? n : REPORT_HEAD, tail = n - head;
        char* buf = malloc(n + 64);
        if (!buf) return -1;
        while (tail > 0) {
            tail = tail * 4 / 5;
            memcpy(buf, log, head);
            int m = (int)head;
            m += snprintf(buf + m, 64, "\n[... %u bytes left out ...]\n", (unsigned)(whole - head - tail));
            memcpy(buf + m, log + n - tail, tail);
            len = pack(buf, m + tail, packed, QR_MAX_CHARS);
            if (len) break;
        }
        if (!len) len = pack(log, head < 1500 ? head : 1500, packed, QR_MAX_CHARS);
        free(buf);
        if (!len) return -1;
    }
    if (!qrcodegen_encodeText(packed, temp, qrcode, qrcodegen_Ecc_MEDIUM, qrcodegen_VERSION_MIN,
                              qrcodegen_VERSION_MAX, qrcodegen_Mask_AUTO, 1))
        return -1;
    return qrcodegen_getSize(qrcode);
}

int text_qr(const char* text, uint8_t* qrcode) {
    static uint8_t temp[qrcodegen_BUFFER_LEN_MAX];
    if (!qrcodegen_encodeText(text, temp, qrcode, qrcodegen_Ecc_MEDIUM, qrcodegen_VERSION_MIN, qrcodegen_VERSION_MAX,
                              qrcodegen_Mask_AUTO, 1))
        return -1;
    return qrcodegen_getSize(qrcode);
}

int qr_module(const uint8_t* qrcode, int x, int y) { return qrcodegen_getModule(qrcode, x, y); }

// (the QR code generator itself, MIT licence, built here with the rest of the app)
#include "../third_party/qrcodegen/qrcodegen.c"
