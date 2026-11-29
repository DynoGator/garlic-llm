// (1.21) Settings (OPTIONS on the chat screen) and its pages, drawn as Garlic Imagine draws its own: the same rows,
// lists, theme picker and Custom theme page; the QR code page (the API's address, the report) and the controls.
// Included by ui.c (main.c runs the pages).

// Where to draw text (its top) so that its capitals sit centred on cy: texts of different sizes centred on their
// line boxes look out of line, their baselines do not match
static int mid(const Font* f, int cy) { return cy - f->ascent * 13 / 20; }

// The top band: the logo and "Garlic LLM" on the left, then where this page is after a thin line
static void set_header(const char* sub) {
    draw_image(&logo_s, 64, (HEADER_H - logo_s.h) / 2 - 2, 255);
    int tx = 64 + (logo_s.w ? logo_s.w + 14 : 0), top = (HEADER_H - font_big.line) / 2, base = top + font_big.ascent;
    tx = draw_str(&font_big, tx, top, "Garlic", 0xFFFFFF);
    tx = draw_str(&font_big, tx + font_big.space, top, "LLM", C_ACCENT_HI);
    if (sub) {   // (another size of type: lined up on the same baseline, not on the centre of its line)
        int cap = font_big.ascent * 7 / 10;
        fill(tx + 26, base - cap, 1, cap + 6, C_LINE_HI);
        draw_str(&font, tx + 52, base - font.ascent, sub, C_TEXT_DIM);
    }
}

static int wrap_text(const char* s, int x, int y, int width, uint32_t rgb, int plain) {   // returns its height
    static Layout* L[8];
    static int k;
    Layout* l = layout_get(&L[k++ % 8], s, strlen(s), width, rgb == C_TEXT_DIM || rgb == C_TEXT_MUTED ? &PAL_NOTE : &PAL_AI,
                           plain);
    draw_layout(l, x, y);
    return l->height;
}

// The look of the rows and buttons: a soft top highlight over a darker base, and a thin rim. Big cards only get a
// lighter top edge (a highlight over half of a big card reads as a band).
static void raised(int x, int y, int w, int h, int r, uint32_t base, int focused) {
    rrect(x, y + 3, w, h, r, 0x020814, 110);   // its shadow
    rrect(x, y, w, h, r, base, 255);
    if (h <= 90) {
        int rad[4] = {r, r, 0, 0};
        rrect4(x + 1, y + 1, w - 2, h / 2, rad, 0, 0xFFFFFF, focused ? 16 : 9);
    } else fill_a(x + r, y + 1, w - 2 * r, 1, 0xFFFFFF, 40);
    rrect_line(x, y, w, h, r, focused ? 2 : 1, focused ? C_ACCENT_HI : C_LINE, 255);
}

static void chevron_down(int cx, int cy, uint32_t rgb) {
    line(cx - 7, cy - 3, cx, cy + 4, 2.6f, rgb, 255);
    line(cx, cy + 4, cx + 7, cy - 3, 2.6f, rgb, 255);
}

// A chevron pointing right (dir 1) or left (-1), centred on (cx, cy): "this opens a page"
static void chevron_side(int cx, int cy, int dir, uint32_t rgb) {
    line(cx - 4 * dir, cy - 8, cx + 4 * dir, cy, 2.6f, rgb, 255);
    line(cx + 4 * dir, cy, cx - 4 * dir, cy + 8, 2.6f, rgb, 255);
}

static void tick(int cx, int cy, uint32_t rgb) {
    line(cx - 8, cy, cx - 2, cy + 6, 3.0f, rgb, 255);
    line(cx - 2, cy + 6, cx + 9, cy - 7, 3.0f, rgb, 255);
}

static void switch_pill(int x, int cy, int on) {   // a toggle, 64 x 34
    rrect(x, cy - 17, 64, 34, 17, on ? C_ACCENT : 0x12264A, 255);
    rrect_line(x, cy - 17, 64, 34, 17, 1, on ? C_ACCENT_HI : C_LINE_HI, 255);
    circle(on ? x + 47 : x + 17, cy, 12, 0, on ? 0xFFFFFF : 0x8A9CBB, 255);
}

// Text cut with "…" to fit width (for values such as a key or an address in a row)
static void draw_fit(const Font* f, int x, int y, const char* s, int width, uint32_t rgb, int right_edge) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%s", s);
    if (str_width(f, buf) > width) {
        size_t n = strlen(buf);
        while (n > 0 && str_width(f, buf) + str_width(f, "\xE2\x80\xA6") > width) {
            do n--;
            while (n > 0 && ((unsigned char)buf[n] & 0xC0) == 0x80);
            buf[n] = 0;
        }
        strcat(buf, "\xE2\x80\xA6");
    }
    draw_str(f, right_edge ? x - str_width(f, buf) : x, y, buf, rgb);
}

void draw_settings_page(const char* path, const char* title, const SetRow* rows, int n, int focus, const char* note,
                        const char* toast, float toast_alpha) {
    draw_background();
    set_header(path);
    int rtl = lang_rtl(ui_lang);
    const int w = 1240, x = (SCREEN_W - w) / 2;
    int y = HEADER_H + 46;
    if (rtl) draw_str(&font_big, x + w - str_width(&font_big, title), y, title, 0xFFFFFF);
    else draw_str(&font_big, x, y, title, 0xFFFFFF);
    y += font_big.line + 26;
    for (int i = 0; i < n; i++) {
        const SetRow* r = &rows[i];
        int info = r->kind == SR_INFO, fo = i == focus && !info;
        int h = info ? 64 : r->desc ? 112 : 84;
        int cy = y + (h - 12) / 2;
        if (!info) raised(x, y, w, h - 12, 18, fo ? C_SURFACE_HI : C_SURFACE, fo);
        else fill(x + 24, y + h - 13, w - 48, 1, C_LINE);
        // the label (and its line under it), on the reading side
        int ly = r->desc && !info ? cy - (font.line + 4 + font_small.line) / 2 : mid(&font, cy);
        uint32_t lc = info ? C_TEXT_DIM : fo ? 0xFFFFFF : C_TEXT;
        int lw = str_width(&font, r->label);
        if (rtl) draw_str(&font, x + w - 36 - lw, ly, r->label, lc);
        else draw_str(&font, x + 36, ly, r->label, lc);
        if (r->desc && !info) {
            int dy = ly + font.line + 4;
            if (rtl) draw_str(&font_small, x + w - 36 - str_width(&font_small, r->desc), dy, r->desc, C_TEXT_MUTED);
            else draw_str(&font_small, x + 36, dy, r->desc, C_TEXT_MUTED);
        }
        // the other side: a chevron, a switch, or the value
        int edge = rtl ? x + 36 : x + w - 36;   // the outer edge of what goes there
        if (r->kind == SR_PAGE || r->kind == SR_ACTION) {
            chevron_side(rtl ? edge + 6 : edge - 6, cy, rtl ? -1 : 1, fo ? C_ACCENT_HI : C_TEXT_MUTED);
        } else if (r->kind == SR_SWITCH) {
            const char* t = tr(r->on ? S_SET_ON : S_SET_OFF);
            int sx = rtl ? edge : edge - 64;
            switch_pill(sx, cy, r->on);
            int tw = str_width(&font_small, t);
            draw_str(&font_small, rtl ? sx + 64 + 16 : sx - 16 - tw, mid(&font_small, cy), t, C_TEXT_DIM);
        } else if (r->value) {
            const Font* vf = info ? &font_small : &font;
            int room = w - 72 - lw - 60 - (r->kind == SR_CHOICE ? 32 : 0);   // (what the label leaves)
            if (r->kind == SR_CHOICE) {
                if (rtl) chevron_down(edge + 8, cy, C_ACCENT_HI), draw_fit(vf, edge + 32, mid(vf, cy), r->value, room, C_TEXT, 0);
                else chevron_down(edge - 8, cy, C_ACCENT_HI), draw_fit(vf, edge - 32, mid(vf, cy), r->value, room, C_TEXT, 1);
            } else draw_fit(vf, edge, mid(vf, cy), r->value, room, C_TEXT, !rtl);
        }
        y += h;
    }
    if (note && note[0]) {
        y += 12;
        wrap_text(note, x + 36, y, w - 72, C_TEXT_DIM, 1);   // (a right-to-left paragraph lays itself out from the right)
    }
    const SetRow* f = focus >= 0 && focus < n ? &rows[focus] : NULL;
    StrId act = !f ? S_SET_CHOOSE : f->kind == SR_PAGE || f->kind == SR_ACTION ? S_SET_OPEN : S_SET_CHANGE;
    Hint fh[] = {{BTN_CROSS, act}, {BTN_CIRCLE, S_SET_BACK}};
    if (f) draw_footer(fh, 2, NULL);
    else draw_footer(fh + 1, 1, NULL);
    if (toast && toast_alpha > 0) draw_toast(toast, toast_alpha, 0);
}

void draw_settings_menu(const char* title, const char* const* items, int n, int focus, int chosen) {
    ui_backdrop_draw();
    fill_a(0, 0, SCREEN_W, SCREEN_H - FOOTER_H, 0x020814, 90);
    Hint fh[] = {{BTN_CROSS, S_SET_CHOOSE}, {BTN_CIRCLE, S_SET_CLOSE}};
    draw_footer(fh, 2, NULL);
    const int item_h = 58, w = 640, rows = n > 13 ? 13 : n;   // (a long list scrolls with the focus)
    int top = focus < rows ? 0 : focus - rows + 1;
    int head = font_small.line + 34, h = head + rows * item_h + 18;
    int x = (SCREEN_W - w) / 2, y = (SCREEN_H - FOOTER_H - h) / 2;
    if (y < 24) y = 24;
    raised(x, y, w, h, 22, C_PANEL, 0);
    int rtl = lang_rtl(ui_lang);   // (right to left: the texts on the right, the tick on the left)
    draw_str(&font_small, rtl ? x + w - 28 - str_width(&font_small, title) : x + 28, y + 18, title, C_TEXT_MUTED);
    int iy = y + head;
    for (int i = top; i < n && i < top + rows; i++) {
        if (i == focus) raised(x + 12, iy + 2, w - 24, item_h - 4, 14, C_SURFACE_HI, 1);
        draw_str(&font, rtl ? x + w - 32 - str_width(&font, items[i]) : x + 32, mid(&font, iy + item_h / 2), items[i],
                 i == focus ? 0xFFFFFF : C_TEXT);
        if (i == chosen) tick(rtl ? x + 44 : x + w - 44, iy + item_h / 2, C_ACCENT_HI);
        iy += item_h;
    }
}

// The themes in two columns, each with a dot of its colour (drawn as it is, the theme held off); the Custom one's dot
// is white with a red question mark, Carbon's dark with a red ring
void draw_theme_menu(const char* title, const char* const* items, const uint32_t* dots, int n, int focus, int chosen,
                     int custom, int carbon) {
    ui_backdrop_draw();
    fill_a(0, 0, SCREEN_W, SCREEN_H - FOOTER_H, 0x020814, 90);
    Hint fh[] = {{BTN_CROSS, focus == custom ? S_SET_OPEN : S_SET_CHOOSE}, {BTN_CIRCLE, S_SET_CLOSE}};
    draw_footer(fh, 2, NULL);
    const int item_h = 60, cw = 390, pad = 14, w = 2 * cw + 3 * pad;
    int rtl = lang_rtl(ui_lang), head = font_small.line + 34, h = head + (n + 1) / 2 * item_h + 18;
    int x = (SCREEN_W - w) / 2, y = (SCREEN_H - FOOTER_H - h) / 2;
    if (y < 24) y = 24;
    raised(x, y, w, h, 22, C_PANEL, 0);
    draw_str(&font_small, rtl ? x + w - 28 - str_width(&font_small, title) : x + 28, y + 18, title, C_TEXT_MUTED);
    for (int i = 0; i < n; i++) {
        int c = rtl ? 1 - i % 2 : i % 2, cx = x + pad + c * (cw + pad), iy = y + head + i / 2 * item_h, cy = iy + item_h / 2;
        if (i == focus) raised(cx, iy + 2, cw, item_h - 4, 14, C_SURFACE_HI, 1);
        int dx = rtl ? cx + cw - 34 : cx + 34;
        th_skip = 1;
        circle((float)dx, (float)cy, 14, 0, dots[i], 255);
        if (i == custom) draw_str(&font_bold, dx - str_width(&font_bold, "?") / 2, mid(&font_bold, cy), "?", 0xE0262E);
        if (i == carbon) circle((float)dx, (float)cy, 14, 3, 0xD32F2F, 255);
        th_skip = 0;
        if (i != carbon) circle((float)dx, (float)cy, 14, 1.5f, 0xFFFFFF, i == focus ? 120 : 55);
        uint32_t lc = i == focus ? 0xFFFFFF : C_TEXT;
        if (rtl) draw_str(&font, cx + cw - 64 - str_width(&font, items[i]), mid(&font, cy), items[i], lc);
        else draw_str(&font, cx + 64, mid(&font, cy), items[i], lc);
        if (i == chosen) tick(rtl ? cx + 30 : cx + cw - 30, cy, C_ACCENT_HI);
        else if (i == custom) chevron_side(rtl ? cx + 28 : cx + cw - 28, cy, rtl ? -1 : 1, C_TEXT_MUTED);
    }
}

// The Custom theme's page: four sliders (Red, Green, Blue: the colour each would give along its track; Saturation:
// from grey to the colour), the black background's switch, the colour code, and a card with the colour and a button
// and a switch in the theme as it is now.
void draw_custom_theme(uint32_t rgb, int sat, int dark, int focus, const char* toast, float toast_alpha) {
    draw_background();
    set_header(tr(S_SETTINGS));
    int rtl = lang_rtl(ui_lang);
    const int w = 1240, x = (SCREEN_W - w) / 2, pv_w = 330, rw = w - pv_w - 30, row_h = 84;
    const char* title = tr(S_CUSTOM_TITLE);
    int y = HEADER_H + 46;
    draw_str(&font_big, rtl ? x + w - str_width(&font_big, title) : x, y, title, 0xFFFFFF);
    y += font_big.line + 26;
    int rx = rtl ? x + pv_w + 30 : x, px = rtl ? x : x + rw + 30, top = y;
    int R = rgb >> 16 & 255, G = rgb >> 8 & 255, B = rgb & 255;
    const char* labels[6] = {tr(S_THEME_RED), tr(S_THEME_GREEN), tr(S_THEME_BLUE), tr(S_C_SAT), tr(S_C_BLACK),
                             tr(S_C_HEX)};
    char hex[16];
    snprintf(hex, sizeof(hex), "#%02X%02X%02X", R, G, B);
    for (int i = 0; i < 6; i++, y += row_h) {
        int fo = i == focus, cy = y + (row_h - 12) / 2;
        raised(rx, y, rw, row_h - 12, 18, fo ? C_SURFACE_HI : C_SURFACE, fo);
        uint32_t lc = fo ? 0xFFFFFF : C_TEXT;
        if (rtl) draw_str(&font, rx + rw - 36 - str_width(&font, labels[i]), mid(&font, cy), labels[i], lc);
        else draw_str(&font, rx + 36, mid(&font, cy), labels[i], lc);
        if (i < 4) {   // a slider: its track, where the value is, and the number
            int v = i < 3 ? (i == 0 ? R : i == 1 ? G : B) : sat, vmax = i < 3 ? 255 : 100;
            char num[16];
            snprintf(num, sizeof(num), i < 3 ? "%d" : "%d %%", v);
            int t0 = rtl ? rx + 150 : rx + 250, t1 = rtl ? rx + rw - 250 : rx + rw - 150, tw = t1 - t0;
            float gy = 0.299f * R + 0.587f * G + 0.114f * B;
            th_skip = 1;
            for (int k = 0; k < tw; k++) {
                float u = (float)k / (tw - 1);
                if (rtl) u = 1 - u;
                int cr = R, cg = G, cb = B;
                if (i == 0) cr = (int)(u * 255 + 0.5f);
                else if (i == 1) cg = (int)(u * 255 + 0.5f);
                else if (i == 2) cb = (int)(u * 255 + 0.5f);
                else cr = (int)(gy + (R - gy) * u + 0.5f), cg = (int)(gy + (G - gy) * u + 0.5f), cb = (int)(gy + (B - gy) * u + 0.5f);
                int top_y = cy - 7, hh = 14;
                if (k < 7 || k >= tw - 7) {   // rounded ends
                    int e = k < 7 ? 7 - k : k - (tw - 8);
                    int cut = 7 - (int)sqrtf((float)(49 - e * e));
                    top_y += cut, hh -= 2 * cut;
                }
                fill(t0 + k, top_y, 1, hh, (uint32_t)cr << 16 | (uint32_t)cg << 8 | (uint32_t)cb);
            }
            th_skip = 0;
            rrect_line(t0 - 1, cy - 8, tw + 2, 16, 8, 1, C_LINE_HI, 255);
            float u = (float)v / vmax;
            int kx = rtl ? t1 - (int)(u * tw) : t0 + (int)(u * tw);
            circle((float)kx, (float)cy, fo ? 15 : 13, 0, 0xFFFFFF, 255);
            circle((float)kx, (float)cy, fo ? 15 : 13, 2, fo ? C_ACCENT_HI : C_LINE_HI, 255);
            int nw = str_width(&font, num);
            draw_str(&font, rtl ? rx + 36 : rx + rw - 36 - nw, mid(&font, cy), num, fo ? 0xFFFFFF : C_TEXT_DIM);
        } else if (i == 4) {   // the black background: a switch
            const char* t = tr(dark ? S_SET_ON : S_SET_OFF);
            int sx = rtl ? rx + 36 : rx + rw - 36 - 64;
            switch_pill(sx, cy, dark);
            int tw = str_width(&font_small, t);
            draw_str(&font_small, rtl ? sx + 64 + 16 : sx - 16 - tw, mid(&font_small, cy), t, C_TEXT_DIM);
        } else {   // the colour code, and a little square of the colour
            int hw = str_width(&font, hex), sw = 40;
            int hx = rtl ? rx + 36 + sw + 18 : rx + rw - 36 - sw - 18 - hw, sx = rtl ? rx + 36 : rx + rw - 36 - sw;
            draw_str(&font, hx, mid(&font, cy), hex, fo ? 0xFFFFFF : C_TEXT);
            th_skip = 1;
            rrect(sx, cy - sw / 2, sw, sw, 10, rgb, 255);
            th_skip = 0;
            rrect_line(sx, cy - sw / 2, sw, sw, 10, 1, 0xFFFFFF, 70);
        }
    }
    // the card: the colour itself, then the theme as it is now (an accent button and a switch on)
    int ch = 6 * row_h - 12;
    raised(px, top, pv_w, ch, 22, C_PANEL, 0);
    int sq = pv_w - 80;
    th_skip = 1;
    rrect(px + 40, top + 40, sq, 170, 18, rgb, 255);
    th_skip = 0;
    rrect_line(px + 40, top + 40, sq, 170, 18, 1, 0xFFFFFF, 60);
    draw_center(&font_big, px + pv_w / 2, top + 40 + 170 + 22, hex, 0xFFFFFF);
    int by = top + 40 + 170 + 22 + font_big.line + 34;
    const char* cr = tr(S_WRITE);
    int bw = str_width(&font, cr) + 80;
    raised(px + (pv_w - bw) / 2, by, bw, 64, 32, C_ACCENT, 1);
    draw_center(&font, px + pv_w / 2, mid(&font, by + 32), cr, 0xFFFFFF);
    switch_pill(px + (pv_w - 64) / 2, by + 64 + 52, 1);
    // what the buttons do here
    Hint fh[2];
    if (focus < 4) fh[0] = (Hint){BTN_LEFTRIGHT, S_SET_ADJUST};
    else fh[0] = (Hint){BTN_CROSS, focus == 5 ? S_SET_TYPE : S_SET_CHANGE};
    fh[1] = (Hint){BTN_CIRCLE, S_SET_BACK};
    draw_footer(fh, 2, NULL);
    if (toast && toast_alpha > 0) draw_toast(toast, toast_alpha, 0);
}

// The QR code fills the height on the left (its modules as large as they can be); on the right the page's title,
// its lines (an address, a key: each on its own line) and a paragraph.
void draw_qr_page(const char* path, const char* title, const uint8_t* qr, int size, QrModule qr_dark,
                  const char* const* lines, int n, const char* para) {
    draw_background();
    set_header(path);
    int px = size ? (SCREEN_H - HEADER_H - FOOTER_H - 60) / (size + 8) : 0;
    if (px > 14) px = 14;
    int qs = size ? (size + 8) * px : 0, qx = 100, qy = HEADER_H + (SCREEN_H - HEADER_H - FOOTER_H - qs) / 2;
    if (size) {
        int quiet = 4;
        th_skip = 1;
        fill(qx, qy, qs, qs, 0xFFFFFF);
        for (int my = 0; my < size; my++)
            for (int mx = 0; mx < size; mx++)
                if (qr_dark(qr, mx, my)) fill(qx + (mx + quiet) * px, qy + (my + quiet) * px, px, px, 0x000000);
        th_skip = 0;
    }
    int tx = qx + qs + 80, tw = SCREEN_W - tx - 100, y = HEADER_H + 60, rtl = lang_rtl(ui_lang);
    if (str_width(&font_big, title) <= tw) {   // (a title too long for one line of the big type wraps in the body's)
        draw_str(&font_big, rtl ? tx + tw - str_width(&font_big, title) : tx, y, title, 0xFFFFFF);
        y += font_big.line + 26;
    } else y += wrap_text(title, tx, y, tw, 0xFFFFFF, 1) + 26;
    for (int i = 0; i < n; i++) {
        draw_fit(&font, rtl ? tx + tw : tx, y, lines[i], tw, i ? C_TEXT_DIM : C_ACCENT_HI, rtl);
        y += font.line + 10;
    }
    if (para && para[0]) wrap_text(para, tx, y + 18, tw, C_TEXT, 1);
    Hint fh[] = {{BTN_CIRCLE, S_SET_BACK}};
    draw_footer(fh, 1, NULL);
}

// The controls: a glyph (or two) for each button and what it does on the chat screen; the keyboard's own under them
void draw_help(void) {
    draw_background();
    set_header(tr(S_SETTINGS));
    static const struct {
        int b1, b2;
        StrId what;
    } rows[] = {
        {BTN_CROSS, -1, S_HELP_CROSS},       {BTN_SQUARE, -1, S_HELP_SQUARE}, {BTN_CIRCLE, -1, S_HELP_CIRCLE},
        {BTN_TRIANGLE, -1, S_NEW_CHAT},      {BTN_UPDOWN, -1, S_HELP_UPDOWN}, {BTN_L1, -1, S_HELP_L1},
        {BTN_R1, -1, S_HELP_R1},             {BTN_R3, -1, S_HELP_R3},         {BTN_L2, BTN_R2, S_HELP_L2R2},
        {BTN_L3, -1, S_HELP_L3},             {BTN_OPTIONS, -1, S_SETTINGS},
    };
    const int n = (int)(sizeof(rows) / sizeof(rows[0])), w = 1240, x = (SCREEN_W - w) / 2, row_h = 58;
    int rtl = lang_rtl(ui_lang), y = HEADER_H + 36;
    const char* title = tr(S_OPT_HELP);
    draw_str(&font_big, rtl ? x + w - str_width(&font_big, title) : x, y, title, 0xFFFFFF);
    y += font_big.line + 18;
    for (int i = 0; i < n; i++, y += row_h) {
        int cy = y + row_h / 2;
        if (i) fill(x + 24, y, w - 48, 1, C_LINE);
        Hint h1 = {rows[i].b1, rows[i].what}, h2 = {rows[i].b2 >= 0 ? rows[i].b2 : 0, rows[i].what};
        int gw = hint_width(&h1) - 10 - str_width(&font_small, tr(rows[i].what));
        if (rows[i].b2 >= 0) gw += 8 + hint_width(&h2) - 10 - str_width(&font_small, tr(rows[i].what));
        int gx = rtl ? x + w - 36 - gw : x + 36;
        int bw = draw_btn(rows[i].b1, gx, cy);
        if (rows[i].b2 >= 0) draw_btn(rows[i].b2, gx + bw + 8, cy);
        const char* s = tr(rows[i].what);
        if (rtl) draw_str(&font, x + w - 36 - 190 - str_width(&font, s), mid(&font, cy), s, C_TEXT);
        else draw_str(&font, x + 36 + 190, mid(&font, cy), s, C_TEXT);
    }
    wrap_text(tr(S_HELP_KB), x + 36, y + 18, w - 72, C_TEXT_DIM, 1);
    Hint fh[] = {{BTN_CIRCLE, S_SET_BACK}};
    draw_footer(fh, 1, NULL);
}

// The colours the web chat takes (api.c's GET /garlic/ui): the interface's own, turned by the theme; the background's
// two ends as the background is drawn (a dark theme and Carbon draw it their own way)
int ui_theme_palette(const char** names, uint32_t* rgb, int max) {
    static const struct {
        const char* name;
        uint32_t c;
    } P[] = {{"accent", C_ACCENT},   {"accent_hi", C_ACCENT_HI},   {"text", C_TEXT},       {"text_dim", C_TEXT_DIM},
             {"text_muted", C_TEXT_MUTED}, {"surface", C_SURFACE}, {"surface_hi", C_SURFACE_HI}, {"line", C_LINE},
             {"line_hi", C_LINE_HI}, {"user", C_USER},             {"panel", C_PANEL},     {"green", C_GREEN},
             {"red", C_RED}};
    int n = 0;
    if (n < max) names[n] = "bg_top", rgb[n++] = bg ? bg[(HEADER_H + 8) * SCREEN_W + SCREEN_W / 2] & 0xFFFFFF : C_BG_TOP;
    if (n < max) names[n] = "bg_bot", rgb[n++] = bg ? bg[(SCREEN_H - FOOTER_H - 8) * SCREEN_W + 40] & 0xFFFFFF : C_BG_BOT;
    for (int i = 0; i < (int)(sizeof(P) / sizeof(P[0])) && n < max; i++) names[n] = P[i].name, rgb[n++] = tc(P[i].c);
    return n;
}
