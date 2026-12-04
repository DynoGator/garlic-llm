// (1.21) The log as a QR code, for a phone photo of the TV (Settings > Report and log), and QR codes of short texts
// (the API's address). report.c.
#pragma once
#include <stddef.h>
#include <stdint.h>

// The QR code buffer these fill (qrcodegen_BUFFER_LEN_MAX bytes).
#define REPORT_QR_BYTES 3918
// The start of the log a QR code keeps when the whole log does not fit
#define REPORT_HEAD 2500
// log (n bytes) -> QR code in qrcode; returns its side in modules, -1 on failure. The text is deflated, written in
// base45 after "GL1:" (pc/read_report.py undoes it); a log too long for the largest QR code keeps its start and as
// much of its end as fits. whole: the log's size; when it is more than n, log holds its first REPORT_HEAD bytes or
// more, then its last bytes (the line about what was left out counts from whole).
int report_qr(const char* log, size_t n, size_t whole, uint8_t* qrcode);
// text (a link) -> QR code in qrcode; its side in modules, -1 on failure
int text_qr(const char* text, uint8_t* qrcode);
// whether module (x, y) of a QR code is dark
int qr_module(const uint8_t* qrcode, int x, int y);
