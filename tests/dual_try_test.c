// Host test of chat/dual_try.inc, the one-try marker of the jump to the 27B's program (the package with both models),
// through starts in main.c's order: the 9B's program at start-up (the model chosen last, the marker, the list of
// models), a switch to the 27B (dual_exec: Settings, an API request, the list), and how the 27B's start ends (ready,
// a crash or a hang while it loads, the app closed on the loading bar, its program not started at all).
// What it checks: a 27B that does not get to ready never comes back by itself at the next start (the list instead, and
// the choice back to the 9B); one that got to ready comes back as before; a marker left from an old start with the 9B
// chosen is only deleted; a marker that cannot be written does not stop the 27B.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/dual_try_test.c -o build/dual_try_test.exe
//   && build/dual_try_test.exe build
// The argument is a scratch folder for the marker.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#define test_commit _commit
#else
#include <unistd.h>
#define test_commit fsync
#endif

static int checks, fails;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

static char try_path[512];
static int syncs, sync_size;   // calls of the sync, and the marker's size on the disk at the last one
static long file_size(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}
static int marker(void) { return file_size(try_path) >= 0; }
static int test_sync(int f) {
    syncs++;
    int r = test_commit(f);
    sync_size = (int)file_size(try_path);
    return r;
}
#define DUAL_TRY_FILE try_path
#define DUAL_TRY_SYNC(f) test_sync(f)
#include "dual_try.inc"

// The console: DUAL_FILE (the model chosen last: 9, 27, or 0 when there is no file) and what a start did
static int chosen;
static int list_shown, list_failed, at_jump;
enum { READY, DIES_LOADING, CLOSED_LOADING, NOT_STARTED };

// The 27B's program, started by the 9B's. Returns the model that ends up running: 27, 9 (its program did not start:
// the 9B goes on) or 0 (the app is gone).
static int run27(int how) {
    at_jump = marker();
    if (how == NOT_STARTED) {   // (sceSystemServiceLoadExec returned)
        dual_try_clear();
        return 9;
    }
    if (how == READY) {   // (main.c, after the "ready:" line)
        dual_try_clear();
        return 27;
    }
    return 0;   // (it crashed, the console hung, or the app was closed while it loaded)
}

// main.c dual_exec(27): from the 9B's program (Settings, an API request, the list, its error screen)
static int switch27(int how) {
    dual_try_arm();
    chosen = 27;
    int r = run27(how);
    if (r == 9) chosen = 9;   // (dual_set(DUAL_SELF))
    return r;
}

// The system starts the 9B's program (main.c's order). pick: what the user chooses if the list is shown.
static int app_start(int how27, int pick) {
    int left;
    list_shown = list_failed = at_jump = 0;
    if (dual_try_start(chosen, &left)) {
        dual_try_arm();
        return run27(how27);
    }
    int failed = left && chosen == 27;
    if (failed) chosen = 9;
    if (failed || !chosen) {   // (dual_first)
        list_shown = 1;
        list_failed = failed;
        if (pick == 27) return switch27(how27);
        chosen = 9;
    }
    return 9;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : ".";
    snprintf(try_path, sizeof(try_path), "%s/dual_try_test_marker.txt", dir);
    remove(try_path);

    // the first start: the list, the 9B; no marker anywhere
    chosen = 0;
    CHECK(app_start(READY, 9) == 9 && list_shown && !list_failed && chosen == 9 && !marker());
    CHECK(app_start(READY, 9) == 9 && !list_shown && chosen == 9);

    // issue #43: a switch to the 27B (Settings) and its start dies (or the console hangs). The marker is on the disk,
    // synced, while the 27B's program starts
    int s0 = syncs;
    CHECK(switch27(DIES_LOADING) == 0 && at_jump && marker() && chosen == 27);
    CHECK(syncs == s0 + 1 && sync_size > 60);
    // the next start does not start the 27B again: the list says why, the marker is gone, the choice is the 9B
    CHECK(app_start(DIES_LOADING, 9) == 9 && list_shown && list_failed && !at_jump && !marker() && chosen == 9);
    // and the one after starts the 9B as always
    CHECK(app_start(DIES_LOADING, 9) == 9 && !list_shown && !marker());

    // the app closed while the list was on the screen: the choice is already the 9B
    CHECK(switch27(DIES_LOADING) == 0 && marker());
    chosen = 27;
    {   // (the start that shows the list, then the app closed there: no choice made)
        int left;
        CHECK(!dual_try_start(chosen, &left) && left);
        chosen = 9;   // (main.c: dual_set(9) before the list)
    }
    CHECK(app_start(READY, 27) == 9 && !list_shown && chosen == 9 && !marker());

    // a 27B that gets to ready: the marker goes, and the next start goes straight to the 27B as before
    CHECK(switch27(READY) == 27 && at_jump && !marker() && chosen == 27);
    CHECK(app_start(READY, 9) == 27 && at_jump && !list_shown && !marker() && chosen == 27);
    CHECK(app_start(READY, 9) == 27 && !list_shown && !marker());

    // the 27B chosen last, the app closed on its loading bar: the next start shows the list; choosing the 27B there
    // tries once more, and once it is ready the start after goes straight to it
    CHECK(app_start(CLOSED_LOADING, 9) == 0 && at_jump && marker() && chosen == 27);
    CHECK(app_start(READY, 27) == 27 && list_shown && list_failed && !marker() && chosen == 27);
    CHECK(app_start(READY, 9) == 27 && !list_shown && !marker());

    // a 27B that never starts on this console, the user choosing it again each time: only the first start closes the
    // app without the list; every one after shows it first
    chosen = 27;
    int closed_alone = 0;
    for (int i = 0; i < 8; i++) {
        int r = app_start(DIES_LOADING, 27);
        if (!r && !list_shown) closed_alone++;
        if (i) CHECK(list_shown && list_failed);
    }
    CHECK(closed_alone == 1);
    CHECK(app_start(DIES_LOADING, 9) == 9 && list_shown && list_failed && chosen == 9 && !marker());

    // the 27B's program not started at all (LoadExec returned): no marker left, the 9B goes on
    CHECK(switch27(NOT_STARTED) == 9 && at_jump && !marker() && chosen == 9);
    chosen = 27;
    CHECK(app_start(NOT_STARTED, 9) == 9 && at_jump && !marker() && !list_shown);

    // a marker left with the 9B chosen (the 27B's error screen chose the 9B for the next start): only deleted
    CHECK(switch27(DIES_LOADING) == 0 && marker());
    chosen = 9;
    CHECK(app_start(READY, 27) == 9 && !list_shown && !marker());

    // the marker's own text says what it is
    dual_try_arm();
    char text[400] = {0};
    FILE* f = fopen(try_path, "rb");
    size_t n = f ? fread(text, 1, sizeof(text) - 1, f) : 0;
    if (f) fclose(f);
    CHECK(n > 60 && !strncmp(text, "Garlic LLM", 10) && strstr(text, "27B") && text[n - 1] == '\n');
    CHECK(dual_try_clear() && !dual_try_clear());

    // a marker that cannot be written (no such folder): the 27B starts all the same, nothing to delete
    snprintf(try_path, sizeof(try_path), "%s/no_such_folder_dual_try/marker.txt", dir);
    s0 = syncs;
    CHECK(!dual_try_arm() && syncs == s0);
    chosen = 27;
    CHECK(app_start(READY, 9) == 27 && !list_shown && !at_jump);

    printf("dual_try_test: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
