// Whether a text asks for code: a ``` block, or "def ", "import ", "#include", "function" in it. The 27B's lm_head
// then takes its code pack (engine_lm_pack): main.c start_turn and api_run.inc, tests/engine_t27_test.c.
#ifndef CODE_MODE_H
#define CODE_MODE_H
#include <string.h>

static inline int code_signals(const char* t) {
    return t && (strstr(t, "```") || strstr(t, "def ") || strstr(t, "import ") || strstr(t, "#include") ||
                 strstr(t, "function"));
}

#endif
