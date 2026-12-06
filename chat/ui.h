// Garlic LLM user interface: everything that draws (theme, fonts, markdown, chat, keyboard, voice, loading),
// the chat messages and the on-screen keyboard's logic. No console calls here, so the same code also runs on
// Windows.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define SCREEN_W 1920
#define SCREEN_H 1080

// ---- provided by the platform (main.c on the PS4) ----
extern uint32_t* back;                               // the frame being drawn, 0x80RRGGBB
void say(const char* fmt, ...);                      // log
uint8_t* read_all(const char* path, size_t* size);   // whole file, malloc'd

// ---- languages: chosen from the console's system language ----
// ZH_HANS: Simplified Chinese, ZH_HANT: Traditional Chinese
enum { LANG_ES, LANG_EN, LANG_PT, LANG_RU, LANG_FR, LANG_DE, LANG_AR, LANG_JA, LANG_ZH_HANS, LANG_ZH_HANT, LANG_KO, N_LANGS };
extern int ui_lang;
extern const char* const lang_codes[N_LANGS];   // "es", "en", ..., "zh-Hans", "zh-Hant", "ko"
int lang_from_system(int system_lang);   // OrbisSystemParamLanguage -> LANG_*
int lang_rtl(int lang);                  // written right to left (Arabic)

typedef enum {
    S_TAGLINE, S_EMPTY_HINT, S_WRITE, S_TALK_HOLD, S_STOP, S_NEW_CHAT, S_SCROLL, S_TEMPERATURE, S_CONTEXT,
    S_READING, S_CONTEXT_FULL, S_PLACEHOLDER, S_KB_TYPE, S_KB_DELETE, S_KB_SPACE, S_KB_SHIFT, S_KB_EMOJI,
    S_KB_LETTERS, S_KB_DICTATE, S_KB_SEND, S_KB_CLOSE, S_SPACE_KEY, S_SEND_KEY, S_LISTENING, S_RELEASE_TO_END,
    S_TRANSCRIBING, S_YOUR_MESSAGE, S_SEND, S_EDIT, S_RETRY, S_DISCARD, S_NO_MIC, S_NO_SPEECH, S_ASR_OFF,
    S_HOLD_LONGER, S_PREPARING, S_LOADING_MODEL, S_LOADING_VOICE, S_ERROR_TITLE, S_ERROR_HINT, S_OFFLINE,
    S_SYSTEM_PROMPT, S_LOCAL_GPU, S_PY_RUN, S_PY_EXIT, S_PY_CLICK, S_PY_RCLICK, S_PY_MOVE, S_PY_KEYS, S_PY_BACK,
    S_PY_AGAIN, S_PY_FIX, S_PY_DONE, S_PY_ERROR, S_PY_STOPPED, S_PY_STARTING, S_PY_FIX_MSG, S_PY_FIX_ASK, S_PY_INPUT, S_VOICE_MODE, S_THINKING, S_LISTENING_SHORT, S_VOICE_LOADING, S_VOICE_NO_TTS,
    S_THINK_OFF_HINT, S_THINK_ON_HINT, S_THINK_ON_TOAST, S_THINK_OFF_TOAST, S_THOUGHT, S_THINK_CUT, S_THINK_CHIP,
    S_API_ON, S_API_OFF, S_API_FAILED, S_API_BUSY, S_API_DONE, S_KB_SYSTEM,
    S_MODEL_TITLE, S_MODEL_BUILTIN, S_MODEL_SELECT, S_MODEL_START, S_MODEL_BAD_TITLE, S_MODEL_BAD, S_MODEL_FALLBACK,
    S_MODEL_CONTINUE,
    // (1.21) Settings (OPTIONS)
    S_SETTINGS, S_SET_OPEN, S_SET_CHANGE, S_SET_CHOOSE, S_SET_BACK, S_SET_CLOSE, S_SET_ON, S_SET_OFF, S_SET_ADJUST,
    S_SET_TYPE, S_SET_CONTINUE, S_OPT_APP, S_LANG_AUTO, S_LANG_NEXT_START, S_THEME, S_THEME_BLUE, S_THEME_INDIGO,
    S_THEME_VIOLET, S_THEME_PURPLE, S_THEME_RASPBERRY, S_THEME_RED, S_THEME_ORANGE, S_THEME_AMBER, S_THEME_LIME,
    S_THEME_MINT, S_THEME_TEAL, S_THEME_CYAN, S_THEME_GRAPHITE, S_THEME_BLACK, S_THEME_CARBON, S_THEME_CUSTOM,
    S_THEME_GREEN, S_CUSTOM_TITLE, S_C_SAT, S_C_BLACK, S_C_HEX, S_C_BAD_HEX, S_API_ADDRESS, S_API_L3_HINT,
    S_OPT_REPORT, S_OPT_REPORT_DESC, S_REPORT_TITLE, S_REPORT_HINT, S_LOG_NOW, S_LOG_PREV, S_LOG_PREV_DESC,
    S_OPT_APP_DESC, S_OPT_CHAT, S_OPT_CHAT_DESC, S_OPT_API, S_OPT_API_DESC, S_OPT_HELP, S_OPT_HELP_DESC, S_UI_LANG,
    S_ASR_LANG, S_PROMPT_ROW, S_PROMPT_ROW_DESC, S_PROMPT_GARLIC, S_PROMPT_OWN, S_PROMPT_NONE, S_PROMPT_USE,
    S_PROMPT_RESET, S_PROMPT_RESTORED, S_PROMPT_NEXT, S_PROMPT_OFF_NOTE, S_THINK_LEN, S_THINK_LEN_DESC,
    S_THINK_SHORT, S_THINK_NORMAL, S_THINK_LONG, S_API_AUTOSTART, S_API_NOW_ON, S_API_NOW_OFF, S_API_KEY_SWITCH, S_API_KEY_DESC, S_API_KEY,
    S_API_NO_KEY, S_API_NEW_KEY, S_API_NEW_KEY_DESC, S_API_KEY_MADE, S_API_QR_ROW, S_API_QR_DESC, S_QR_TITLE,
    S_QR_SCAN, S_QR_APPS, S_HELP_CROSS, S_HELP_SQUARE, S_HELP_CIRCLE, S_HELP_L1, S_HELP_R1, S_HELP_R3, S_HELP_L2R2,
    S_HELP_L3, S_HELP_UPDOWN, S_HELP_KB, S_PY_NO_MEMORY, S_PY_UNAVAILABLE, S_MEM_LOW,
    S_DUAL_ROW, S_DUAL_ROW_DESC, S_DUAL_FAST, S_DUAL_SMART, S_DUAL_SWITCHING, S_DUAL_FAILED, S_DUAL_OTHER,
    S_DUAL_27B_UNFINISHED,
    S_NEO_ROW, S_NEO_ROW_DESC, S_NEO_NEXT_START,
    N_STRINGS
} StrId;
const char* tr(StrId id);

// ---- start-up ----
int ui_init(const char* assets_dir);   // fonts, logo, background; 0 = ok
extern const char* ui_error;

// ---- the conversation ----
typedef struct Layout Layout;
enum { MSG_AI, MSG_USER, MSG_NOTE };
typedef struct {
    int who;
    char* text;
    size_t len, cap;
    Layout* lay;      // cached text layout (rebuilt when the text or width changes)
    int think_n;      // the reply was thought first, this many tokens for think_s seconds (think_cut: up to the
    float think_s;    // cap); a short line over the answer says so. 0 = no reasoning.
    int think_cut;
} Msg;

#define MAX_MSGS 200
extern Msg msgs[MAX_MSGS];
extern int n_msgs;
Msg* msg_new(int who);
void msg_append(Msg* m, const char* s, size_t n);
void msgs_clear(void);

typedef struct {
    const char* model;      // "Qwen3.5-9B"
    int pos, max_seq;       // tokens used / context size
    int generating, reading;
    double tok_per_s;
    float temperature;
    int scroll;             // pixels scrolled up from the newest line (draw_chat clamps it)
    double time;            // seconds, for animations
    const char* toast;      // short message at the bottom, NULL = none
    float toast_alpha;
    int can_run;            // the conversation has Python code: R1 runs it
    // "Think" (think_avail: the model can do it): R3 turns thinking on (think_on, up to think_cap tokens); while
    // the newest reply is still reasoning (thinking), its last lines (think_text, think_len bytes), think_n tokens
    // and think_s seconds are shown in its place
    int think_avail, think_on, think_cap, thinking, think_n;
    double think_s;
    const char* think_text;
    size_t think_len;
    // The OpenAI-compatible API (L3): while it is on the header shows api, e.g. "API · 192.168.1.5:8080" (NULL =
    // off); api_busy while the model is answering one of its requests
    const char* api;
    int api_busy;
} ChatView;

void draw_chat(ChatView* v);
void ui_dim(void);              // darkens the chat area (behind the keyboard, voice and confirm panels)
void ui_backdrop_save(void);    // keeps the current picture to draw modal screens over it every frame
void ui_backdrop_draw(void);
// An 8 MB screen buffer from the screen block (direct memory, CPU cached; outside the system RAM), else malloc.
// ui_screen_pool_mb sets the block up (the first call) and says its size, 0 without it.
uint32_t* ui_screen_buf(void);
int ui_screen_pool_mb(void);
void ui_free_caches(void);      // gives back the backdrop and keyboard copies (8 MB each); they return when needed
// The lean build: the backdrop of modal screens only when taken here (at the end of start-up, if there is room)
int ui_backdrop_reserve(void);
// The lean build's savings (screen copies 16 MiB, no keyboard picture, backdrop at start-up only): 1 in the lean build
// until main.c finds a second block of direct memory (the normal mode), 0 otherwise
extern int ui_lean;
// Memory of the text (ui.c): the reserve taken again, whether it was used since the last call, and how many
// allocations failed and how many of the 8 reserve pieces are left; the glyphs read from the font files.
void ui_mem_reserve(void);
int ui_mem_low(void);
void ui_mem_stats(unsigned* failed, int* reserve);
void ui_font_stats(unsigned* reads, unsigned* failed);
void msgs_drop_old(int keep);
extern int ui_alloc_fail_every;   // (tests: every Nth allocation of the text fails)
void draw_loading(float frac, const char* what);
void draw_error(const char* what);
extern int ui_error_other;   // (main.c show_error, the package with both models) its footer: Cross opens the other one
// The models folder (main.c): the list of models to start (names[0] is the built-in one), a smaller line under each
// name (notes), sel selected; then, for a chosen model that cannot be used, its name and the file at fault (detail).
void draw_models(const char* const* names, const char* const* notes, int n, int sel);
extern const char* ui_models_note;   // (main.c dual_first) a line above the list that says why it is shown, or NULL
void draw_model_bad(const char* name, const char* detail);
void draw_toast(const char* text, float alpha, int bottom);   // bottom 0 = above the footer

// ---- (1.21) colour themes, the same as Garlic Imagine's ----
// accent: what the blue accent becomes (-1: the blues as they are; any 0xRRGGBB); sat: its chroma times this (0-1);
// dark: 1 the dark theme (backgrounds and panels towards black), 2 Carbon (dark, woven, pure red accents), 4 pure red
// accents alone (the Red theme). Redraws the background; the next frame is in the new colours.
void ui_theme_ex(int32_t accent, float sat, int dark);
// The interface's own colours by name, as the theme draws them, for the web chat (api.c's GET /garlic/ui): fills
// names[] and rgb[] (0xRRGGBB, at most max) and returns how many
int ui_theme_palette(const char** names, uint32_t* rgb, int max);

// ---- (1.21) Settings (OPTIONS): pages of rows, as in Garlic Imagine ----
// A row opens a page (a chevron), is a choice (its value; Cross opens a list), a switch, an action, or a line of
// information that cannot be selected.
enum { SR_PAGE, SR_CHOICE, SR_SWITCH, SR_ACTION, SR_INFO };
typedef struct {
    const char* label;
    const char* desc;    // a short line under the label (NULL: none)
    const char* value;   // SR_CHOICE / SR_INFO: what it is set to (NULL: none)
    int kind;            // SR_*
    int on;              // SR_SWITCH
} SetRow;
// path: where this page is ("Settings", "Settings › App"), in the top band; note: a paragraph under the rows
void draw_settings_page(const char* path, const char* title, const SetRow* rows, int n, int focus, const char* note,
                        const char* toast, float toast_alpha);
// A list over the page behind it (ui_backdrop_save first): items, the one in focus and the one chosen (a tick)
void draw_settings_menu(const char* title, const char* const* items, int n, int focus, int chosen);
// The themes in two columns, each with a dot of its colour; custom and carbon: their rows (drawn apart)
void draw_theme_menu(const char* title, const char* const* items, const uint32_t* dots, int n, int focus, int chosen,
                     int custom, int carbon);
// The Custom theme: rgb, saturation (0-100), black background; focus 0-3 the sliders Red, Green, Blue and Saturation,
// 4 the black background, 5 the colour code
void draw_custom_theme(uint32_t rgb, int sat, int dark, int focus, const char* toast, float toast_alpha);
// A QR code (module (x, y) is dark when qr_dark(qr, x, y)) on the left; on the right a title, lines and a paragraph
typedef int (*QrModule)(const uint8_t* qr, int x, int y);
void draw_qr_page(const char* path, const char* title, const uint8_t* qr, int size, QrModule qr_dark,
                  const char* const* lines, int n, const char* para);
void draw_help(void);   // the controls: each button and what it does

// ---- footer hints ----
enum { BTN_CROSS, BTN_CIRCLE, BTN_TRIANGLE, BTN_SQUARE, BTN_L1, BTN_R1, BTN_L2, BTN_R2, BTN_UPDOWN, BTN_OPTIONS, BTN_R3,
       BTN_L3, BTN_LEFTRIGHT };
typedef struct {
    int btn;
    StrId label;
} Hint;
void draw_footer(const Hint* hints, int n, const char* right);

// ---- the on-screen keyboard (drawn by the app, driven by the controller) ----
// KB_JA: kana (Shift: katakana until pressed again); KB_KO: two-set hangul, jamo joined into syllables. Chinese
// has no layout here: the system keyboard (OPTIONS) has its input methods.
enum { KB_ES, KB_EN, KB_PT, KB_RU, KB_FR, KB_DE, KB_AR, KB_JA, KB_KO, N_KB_LAYOUTS };
int kb_layout_for(int lang);   // the layout the keyboard opens with in a language (LANG_*)
typedef struct {
    int layout;              // KB_*
    int home;                // the layout it opened with: the language key goes home -> English -> the others
    int page;                // 0 = letters, 1.. = emoji category
    int row, col;
    int shift;               // one letter in capitals
    const char* dead;        // pending accent ("´", "~", "^", "`", "¨") or NULL
    int last_emoji_page;
} Kb;
void kb_init(Kb* kb, int layout);
void kb_move(Kb* kb, int dx, int dy);
int kb_press(Kb* kb, char* out, int max);   // Cross on the selected key; returns 1 for Send
void kb_toggle_emoji(Kb* kb);
void kb_append(char* out, int max, const char* s);
void kb_backspace(char* out);
void draw_keyboard(const Kb* kb, const char* text, double time);

// ---- voice ----
enum { VOICE_RECORDING, VOICE_TRANSCRIBING };
void draw_voice(int phase, const float* levels, int n_levels, float secs, float max_secs, double time);
void draw_confirm(const char* text);   // the transcribed message, to send / edit / retry / discard

// ---- the Python runner's screens (ui_run.inc, used by pyrun.c) ----
// A program's window (turtle, tkinter, pygame) is a canvas of w x h units, scaled to fit between the header and the
// footer; everything is drawn at the TV's resolution, so shapes and text stay sharp.
void cv_begin(int w, int h, uint32_t bg);
void cv_clear(uint32_t rgb);
void cv_rect(float x, float y, float w, float h, int fill, uint32_t fill_rgb, float lw, uint32_t line_rgb);
void cv_oval(float x, float y, float w, float h, int fill, uint32_t fill_rgb, float lw, uint32_t line_rgb);
void cv_line(float x1, float y1, float x2, float y2, float lw, uint32_t rgb);
void cv_polygon(const float* xy, int n, int fill, uint32_t fill_rgb, float lw, uint32_t line_rgb);
void cv_text(float x, float y, const char* s, float size, int bold, uint32_t rgb, int anchor);   // anchor 0-8: nw n ne w c e sw s se
void cv_text_size(const char* s, float size, int bold, float* w, float* h);
void cv_to_canvas(float sx, float sy, float* x, float* y);
void cv_to_screen(float x, float y, float* sx, float* sy);
void draw_run_chrome(const char* title, int mouse, const int* btns, const char* const* labels, int n);   // header, footer
void cv_fill_alpha(float x, float y, float w, float h, uint32_t rgb, int alpha);
void cursor_draw(float sx, float sy);                            // the pointer, taken away again by cursor_undraw()
void cursor_undraw(void);
void draw_console(const char* text, size_t len, const char* title, int bottom, int scroll);   // print() output
void draw_run_end(const char* title, const char* error, int stopped);   // card over the last picture
void draw_run_intro(const char* title, float t);                 // transition from the chat (t 0..1)

// ---- voice mode: talk to Garlic without the chat; only its words are shown ----
enum { VM_IDLE, VM_LISTEN, VM_THINK, VM_SPEAK };
void draw_voice_mode(int state, const char* reply, float level, double time);
