// The jump to the 27B's program, one try (the package with both models; included by main.c, and by
// tests/dual_try_test.c on the PC). The system always starts the 9B's program, which starts the 27B's in its place when
// the 27B was chosen last (main.c, DUAL_FILE). A 27B that cannot start on a console (it crashes, or the console hangs
// on the way) would then close the app at every start, with no way back to the list or to the 9B. So a small file says
// "the 27B's program is starting":
//  - written and synced by the 9B's program just before it starts the 27B's (at start-up, or a switch: Settings, an API
//    request, the list, the 9B's error screen; all of them go through dual_exec), and deleted at once if it did not
//    start;
//  - deleted by the 27B's program when it is ready (main.c, the "ready:" line);
//  - still there at the 9B's next start: the 27B's last start did not get that far (or the app was closed while it
//    loaded). It is deleted, the 27B's program is not started, the choice goes back to the 9B and the list of models
//    says why. Choosing the 27B there tries once more.
// One try, no counters, nothing in Settings.
#ifndef DUAL_TRY_FILE
#define DUAL_TRY_FILE "/data/garlic_dual_try.txt"
#endif
#ifndef DUAL_TRY_SYNC
#define DUAL_TRY_SYNC(f) fsync(f)
#endif

// Just before the 27B's program starts. 1: the marker is on the disk; 0: it could not be written (the start goes on).
static int dual_try_arm(void) {
    static const char text[] = "Garlic LLM: the 27B is starting.\n"
                               "The 27B deletes this file when it is ready. If it is still here at the next start, the "
                               "app shows the list of models instead of starting the 27B again.\n";
    int f = open(DUAL_TRY_FILE, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (f < 0) return 0;
    int n = (int)write(f, text, sizeof(text) - 1);
    int synced = !DUAL_TRY_SYNC(f);
    close(f);
    return n == (int)(sizeof(text) - 1) && synced;
}

// The 27B's program is ready, or it did not start: the marker goes. 1 if there was one.
static int dual_try_clear(void) { return !unlink(DUAL_TRY_FILE); }

// The 9B's program at start-up; chosen: the model chosen last (9, 27, or 0: none yet). 1: start the 27B's program now
// (arm the marker first). 0: the 9B's goes on. *left: the last start's marker was still there (deleted now); with the
// 27B chosen, that start did not get to ready.
static __attribute__((unused)) int dual_try_start(int chosen, int* left) {   // (the 9B's program only)
    *left = dual_try_clear();
    return chosen == 27 && !*left;
}
