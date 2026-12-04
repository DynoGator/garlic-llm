// The second block's one-try marker (the 27B and the 9B; included by main.c, and by tests/ext_try_test.c on the PC).
// The console's bridge finds out by itself, each start, whether there is a second block to have, and gives none when
// there is not (ext_mem.h). What nobody has seen yet is a console where the start dies with the block in hand: the
// video's start or the GPU's first submissions. For that case a small file says "a start is trying the block":
//  - not there at start-up: it is written and synced just before ext_mem_open, and deleted when the GPU self-test has
//    ended (engine.c: it reads and writes the block's first bytes too), or at once when no block came. The long read
//    of the weights comes after that, so closing the app on the loading bar leaves no marker;
//  - there at start-up: the last start did not get that far. It is deleted at once and this start does not ask for
//    the block (the model as on a console without one); the next start asks again.
// One try, no counters, no lists of consoles, nothing in Settings.
#ifndef EXT_TRY_FILE
#define EXT_TRY_FILE "/data/garlic_ext_try.txt"
#endif
#ifndef EXT_TRY_APP
#define EXT_TRY_APP "Garlic LLM 27B"   // (the name in the marker's text)
#endif
#ifndef EXT_TRY_SYNC
#define EXT_TRY_SYNC(f) fsync(f)
#endif

static int ext_try_armed;   // this start wrote the marker and has not deleted it yet

// Start-up, before ext_mem_open. 0: the last start left its marker (deleted now): no block this time.
// 1: ask for the block; *wrote says whether the marker is on the disk (1) or could not be written (0).
static int ext_try_begin(int* wrote) {
    static const char text[] = EXT_TRY_APP ": this start is trying the second block of memory.\n"
                               "The app deletes this file a few seconds later. If it is still here at the next "
                               "start, that start goes without the block.\n";
    *wrote = 0;
    ext_try_armed = 0;
    if (!unlink(EXT_TRY_FILE)) return 0;
    int f = open(EXT_TRY_FILE, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (f < 0) return 1;
    int n = (int)write(f, text, sizeof(text) - 1);
    int synced = !EXT_TRY_SYNC(f);
    close(f);
    ext_try_armed = 1;
    *wrote = n == (int)(sizeof(text) - 1) && synced;
    return 1;
}

// The try is over (the GPU self-test ended, or no block came): the marker goes. 1 if this start had one to delete.
static int ext_try_end(void) {
    if (!ext_try_armed) return 0;
    ext_try_armed = 0;
    return !unlink(EXT_TRY_FILE);
}
