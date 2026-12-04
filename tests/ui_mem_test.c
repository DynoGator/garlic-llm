// ui.c on the PC, built as the 27B's lean app. Checks:
//  - fonts with the Chinese, Japanese, Korean and emoji images left in their files (FONT_LAZY) give every glyph the
//    same image as the fonts read whole, also after the 2 MiB ring has been reused, and draw the same pixels;
//  - with the text's allocations failing (one in N, down to all of them) messages, layouts and the chat screen
//    leave text out but never crash, a message without memory keeps a valid text, and old messages can be dropped;
//  - a layout without a table shares its source instead of copying it, and one built while allocations failed is
//    built again once memory has been given back;
//  - a glyph read that fails leaves the ring's older images there untrusted; the last reserve (the dialogs' backdrop)
//    is given back when nothing else is left.
// Build: cc -std=gnu99 -I chat tests/ui_mem_test.c && ./a.out chat/assets
#define GARLIC_27B 1
#define GARLIC_LEAN 1
#include <stdarg.h>
#include "ui.c"

uint32_t* back;
void say(const char* fmt, ...) { (void)fmt; }
uint8_t* read_all(const char* path, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* d = malloc((size_t)n + 1);
    if (d && fread(d, 1, (size_t)n, f) != (size_t)n) free(d), d = NULL;
    fclose(f);
    if (d) *size = (size_t)n;
    return d;
}

static int checks, fails;
#define CHECK(c)                                                         \
    do {                                                                 \
        checks++;                                                        \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

static int same_glyph(const Glyph* a, const Glyph* b) {
    return a->w == b->w && a->h == b->h && a->bx == b->bx && a->by == b->by && a->adv == b->adv && a->kind == b->kind;
}

static void test_fonts(const char* dir) {
    static const char* names[] = {"font.bin", "font_big.bin", "font_small.bin", "font_bold.bin", "font_italic.bin",
                                  "mono.bin"};
    char path[512];
    for (int k = 0; k < 6; k++) {
        snprintf(path, sizeof(path), "%s/%s", dir, names[k]);
        Font a, b;
        CHECK(font_load_lazy(&a, path) == 0 && font_load_whole(&b, path) == 0);
        if (fails) return;
        int same = a.n == b.n && a.n_seq == b.n_seq && a.space == b.space && a.fallback == b.fallback &&
                   a.line == b.line && a.ascent == b.ascent && a.has_ui == b.has_ui && !memcmp(a.cps, b.cps, a.n * 4);
        for (uint32_t s = 0; same && s < a.n_seq; s++)
            same = a.seq_len[s] == b.seq_len[s] && a.seq_glyph[s] == b.seq_glyph[s] &&
                   a.seq_first[s] == b.seq_first[s] &&   // (seq_cps: the code points after the first)
                   !memcmp(a.seq_cps[s], b.seq_cps[s], 4u * (a.seq_len[s] - 1));
        CHECK(same);
        uint32_t lazy = 0, images = 1, reads0 = lazy_reads;
        uint64_t lazy_bytes = 0;
        for (int pass = 0; pass < 2; pass++)   // (the second pass: the ring was reused many times over)
            for (uint32_t i = 0; i < a.n; i++) {
                Glyph ga, gb;
                glyph_at(&a, (int)i, &ga), glyph_at(&b, (int)i, &gb);
                uint32_t bytes = glyph_bytes(ga.kind, ga.w, ga.h);
                const uint8_t* pa = glyph_bits(&ga);
                images &= same_glyph(&ga, &gb) && (!bytes || (pa && !memcmp(pa, gb.bm, bytes)));
                if (!pass && !ga.bm) lazy++, lazy_bytes += bytes;
            }
        CHECK(images);
        printf("%s: %u glyphs, %u left in the file (%.1f MB), %u reads from it in two passes\n", names[k], a.n, lazy,
               lazy_bytes / 1e6, lazy_reads - reads0);
        if (k == 0) {
            CHECK(lazy > 10000 && lazy_bytes > 15e6);   // (Chinese, Japanese, Korean and emoji)
            // one glyph read, then more than the ring's worth of others, then that glyph again: read again, right
            uint32_t x = 0;
            Glyph gx, gbx;
            while (x < a.n && (glyph_at(&a, (int)x, &gx), gx.bm)) x++;
            glyph_at(&b, (int)x, &gbx);
            glyph_bits(&gx);
            uint32_t head0 = lazy_head, r0;
            for (uint32_t i = x + 1; i < a.n && lazy_head - head0 <= LAZY_RING + 4096; i++) {
                Glyph g;
                glyph_at(&a, (int)i, &g);
                if (!g.bm) a.lazy_at[i] = 0, glyph_bits(&g);
            }
            r0 = lazy_reads;
            const uint8_t* again = glyph_bits(&gx);
            CHECK(lazy_reads == r0 + 1 && again &&
                  !memcmp(again, gbx.bm, glyph_bytes(gx.kind, gx.w, gx.h)));
            // the same text drawn with both: the same pixels (Latin, Chinese, Korean, kana, emoji, a flag, Arabic)
            static const char* s = "Hola 你好世界 안녕하세요 こんにちは 漢字 👍🏽🇵🇪😀 العربية";
            static uint32_t img[SCREEN_W * 80];
            no_clip();
            memset(back, 0, SCREEN_W * 80 * 4);
            draw_ltr(&a, 10, 10, s, s + strlen(s), 0xFFFFFF);
            memcpy(img, back, sizeof(img));
            memset(back, 0, SCREEN_W * 80 * 4);
            draw_ltr(&b, 10, 10, s, s + strlen(s), 0xFFFFFF);
            int lit = 0;
            for (int p = 0; p < SCREEN_W * 80; p++) lit += back[p] != 0;
            CHECK(lit > 1000 && !memcmp(img, back, sizeof(img)));
            // a read that fails where an older image lies (here gx's, at the ring's start): that image is read again
            {
                Glyph gy;
                uint32_t y = x + 1;
                while (y < a.n && (glyph_at(&a, (int)y, &gy), gy.bm || !glyph_bytes(gy.kind, gy.w, gy.h))) y++;
                a.lazy_at[x] = 0;
                uint32_t p0 = (lazy_head / LAZY_RING + 1) * LAZY_RING;
                lazy_head = p0;
                CHECK(glyph_bits(&gx) == lazy_ring);
                lazy_head = p0 + LAZY_RING;   // (gx still there, the next image goes on it)
                uint32_t r1 = lazy_reads, f1 = lazy_failed;
                int fd = a.fd;
                a.fd = -1;
                CHECK(glyph_bits(&gy) == NULL && lazy_failed == f1 + 1);
                a.fd = fd;
                again = glyph_bits(&gx);
                CHECK(lazy_reads == r1 + 1 && again && !memcmp(again, gbx.bm, glyph_bytes(gx.kind, gx.w, gx.h)));
            }
        }
    }
}

static const char* long_reply =
    "Aquí tienes **una tabla** y código:\n\n| Lenguaje | Año | Notas |\n|---|---|---|\n| C | 1972 | rápido |\n"
    "| Python | 1991 | fácil 👍 |\n| 日本語 | 2000 | テスト |\n\n```python\ndef f(x):\n    return x * 2\n```\n\n"
    "Texto en árabe: مرحبا بالعالم، هذا اختبار. Y en coreano: 안녕하세요. 中文的一段话，用来测试换行和宽度。\n"
    "- una lista\n- con elementos\n  - anidados\n\n> una cita larga que ocupa varias líneas para que el texto "
    "se parta en más de una línea en la pantalla del chat de la consola.\n";

static void conversation(int n) {
    for (int k = 0; k < n; k++) {
        Msg* u = msg_new(MSG_USER);
        msg_append(u, "¿Qué es una tabla hash? Explícalo con un ejemplo.", 50);
        Msg* a = msg_new(MSG_AI);
        for (int r = 0; r < 3; r++) msg_append(a, long_reply, strlen(long_reply));
    }
}

static void test_alloc_failures(const char* dir) {
    CHECK(ui_init(dir) == 0);
    ChatView v;
    memset(&v, 0, sizeof(v));
    v.model = "Ternary Bonsai 2.5 27B", v.max_seq = 16384, v.temperature = 0.7f, v.time = 1.0;
    conversation(6);
    draw_chat(&v);
    // a message without a table lays out on its source, also with '|' in code or text; one with a table on its own copy
    Msg* q = &msgs[n_msgs - 2];
    CHECK(q->lay && q->lay->text == q->lay->src);
    CHECK(msgs[n_msgs - 1].lay && msgs[n_msgs - 1].lay->text != msgs[n_msgs - 1].lay->src);
    {
        static const char* bars = "a | b, `x || y`\n| una sola línea con barra\nfin\n```\nif a || b:\n    c |= 1\n```\n|x|";
        Msg* m = msg_new(MSG_AI);
        msg_append(m, bars, strlen(bars));
        draw_chat(&v);
        m = &msgs[n_msgs - 1];
        CHECK(m->lay && m->lay->text == m->lay->src && m->lay->n_lines > 4);
        char* f = format_tables(bars);
        CHECK(f && !strcmp(f, bars));   // (format_tables would have changed nothing)
        free(f);
    }
    static const int every[] = {97, 13, 7, 3, 2, 1};
    for (int e = 0; e < 6; e++) {
        ui_alloc_fail_every = every[e];
        printf("failing one in %d\n", every[e]);
        Msg* a = msg_new(MSG_AI);   // (a reply arriving piece by piece, drawn after each piece, as the app does)
        for (int piece = 0; piece < 40; piece++) {
            msg_append(a, long_reply + piece * 7 % 200, 11);
            CHECK(a->text && strlen(a->text) == a->len);
            v.time += 0.05;
            draw_chat(&v);
        }
        v.scroll = 3000;   // (older messages, laid out again at another width as the keyboard would)
        draw_chat(&v);
        v.scroll = 0;
        conversation(1);
        draw_chat(&v);
    }
    ui_alloc_fail_every = 0;
    {   // a layout built while allocations failed: kept while nothing is given back, built again once old messages go
        Msg* m = msg_new(MSG_AI);
        msg_append(m, "x", 1);
        draw_chat(&v);
        for (int r = 0; r < 3; r++) msg_append(m, long_reply, strlen(long_reply));
        Layout* L = NULL;
        for (int t = 0; t < 8 && !(L && L->partial); t++) {
            ui_alloc_fail_every = 3 + t % 2;
            draw_chat(&v);
            ui_alloc_fail_every = 0;
            L = msgs[n_msgs - 1].lay;
        }
        int lines0 = L ? L->n_lines : 0;
        CHECK(L && L->partial);
        draw_chat(&v);
        CHECK(msgs[n_msgs - 1].lay == L && L->partial && L->n_lines == lines0);   // (not built again every frame)
        msgs_drop_old(n_msgs - 1);
        draw_chat(&v);
        L = msgs[n_msgs - 1].lay;
        CHECK(L && !L->partial && L->n_lines > lines0);
        printf("a layout that lost text: %d lines, %d once old messages went\n", lines0, L ? L->n_lines : 0);
    }
    {   // the last reserve: with the 8 pieces gone, the dialogs' backdrop; a failure says memory is low either way
        CHECK(ui_backdrop_reserve() == 2 && backdrop && ui_backdrop_reserve() == 1);
        (void)ui_mem_low();
        void* r = ui_realloc(NULL, (size_t)1 << 62);
        unsigned failed;
        int reserve;
        ui_mem_stats(&failed, &reserve);
        CHECK(!r && !backdrop && reserve == 0 && ui_mem_low() == 1);
        CHECK(!ui_realloc(NULL, (size_t)1 << 62) && ui_mem_low() == 1);   // (nothing left to give: still said)
        ui_mem_reserve();
    }
    {   // a long table of the shortest rows, with twelve columns: format_tables' output stays within its buffer
        static char t[64 * 1024];
        size_t n = 0;
        n += (size_t)sprintf(t + n, "|a|b|c|d|e|f|g|h|i|j|k|l|\n|-|-|-|-|-|-|-|-|-|-|-|-|\n");
        while (n < sizeof(t) - 64) n += (size_t)sprintf(t + n, "|||||||||||||\n|x|\n");
        size_t lines = 1;
        for (const char* c = t; (c = strchr(c, '\n')); c++) lines++;
        char* f = format_tables(t);
        printf("degenerate table: %zu bytes in, %zu out, %zu lines\n", strlen(t), f ? strlen(f) : 0, lines);
        CHECK(f && strlen(f) < strlen(t) + lines * 200 + 4096 && strlen(f) > 2 * strlen(t));
        free(f);
        Msg* m = msg_new(MSG_AI);
        msg_append(m, t, strlen(t));
        draw_chat(&v);
    }
    ui_alloc_fail_every = 1;   // nothing at all: a new message keeps an empty text that can be read
    Msg* z = msg_new(MSG_AI);
    msg_append(z, "hola", 4);
    CHECK(z->text && z->text[0] == 0 && z->len == 0);
    draw_chat(&v);
    ui_alloc_fail_every = 0;
    msg_append(z, "hola", 4);
    CHECK(!strcmp(z->text, "hola"));
    unsigned failed;
    int reserve;
    ui_mem_stats(&failed, &reserve);
    CHECK(failed > 0);
    printf("allocations made to fail: %u, the chat screen drawn on; reserve pieces left %d of 8\n", failed, reserve);
    msgs_drop_old(4);
    CHECK(n_msgs == 4 && !strcmp(msgs[3].text, "hola"));
    ui_mem_reserve();
    ui_mem_stats(&failed, &reserve);
    CHECK(reserve == 8);
    draw_chat(&v);
    msgs_clear();
    CHECK(n_msgs == 0);
}

int main(int argc, char** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char* dir = argc > 1 ? argv[1] : "chat/assets";
    back = calloc((size_t)SCREEN_W * SCREEN_H, 4);
    lazy_ring = malloc(LAZY_RING);
    test_fonts(dir);
    if (!fails) test_alloc_failures(dir);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
