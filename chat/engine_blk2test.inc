// The second block's part of the start-up check (engine.c's gpu_selftest, after the first block's; included by
// tests/blk2_selftest_test.c on the PC too). The block's first kilobyte, which nothing uses yet, as an input and then
// as an output of the "add" kernel, against a buffer of the first block; then new values written there by the CPU and
// one more submission. A block the GPU does not see as the CPU does would give nonsense weights later, without an
// error. The kilobyte is left as it was found. 0 without a block, or when it is right; -1 with the reason in e->error.
static int gpu_selftest_blk2(Engine* e) {
    enum { M = 256 };   // one group of 256 values
    if (!eng_ext_addr || eng_ext_size < M * 4) return 0;
    uint64_t mark = e->next;
    float* a = (float*)(uintptr_t)gpu_alloc(e, M * 4);
    if (!a) {
        fail(e, "GPU self-test: no memory");
        return -1;
    }
    volatile float* x = (volatile float*)eng_ext_addr;
    uint64_t pa = (uint64_t)(uintptr_t)a, px = (uint64_t)(uintptr_t)eng_ext_addr;
    float was[M];
    for (uint32_t i = 0; i < M; i++) was[i] = x[i];
    const char* what = NULL;
    uint32_t bad = 0, first = 0;
    float got = 0.0f, want = 0.0f;
    double gpu = 0.0;
    int r = 0;
    // 1: a += x (the GPU reads the block); x += a (it writes there)  ->  a = a0 + x0, x = a0 + 2 x0
    for (uint32_t i = 0; i < M; i++) a[i] = 0.25f * i, x[i] = 3.0f + (i & 31);
    __asm__ volatile("sfence" ::: "memory");
    begin(e);
    dispatch(e, e->k_add, args(e, "ppu", pa, px, (uint32_t)M), M / 256, 256);
    dispatch(e, e->k_add, args(e, "ppu", px, pa, (uint32_t)M), M / 256, 256);
    r = submit(e);   // (fail() said why: the GPU did not finish, or the submission was refused)
    gpu += e->last_gpu_seconds;
    for (uint32_t i = 0; i < M && !r; i++) {
        float a0 = 0.25f * i, x0 = 3.0f + (i & 31), ga = a[i], gx = x[i];
        if (ga != a0 + x0) {
            if (!what) what = "read by the GPU", first = i, got = ga, want = a0 + x0;
            bad++;
        } else if (gx != a0 + 2 * x0) {
            if (!what) what = "written by the GPU", first = i, got = gx, want = a0 + 2 * x0;
            bad++;
        }
    }
    // 2: new values in the block at the same address, one more submission: a += x  ->  a = a0 + x0
    if (!r && !what) {
        for (uint32_t i = 0; i < M; i++) a[i] = 2.0f * i, x[i] = -0.5f * (i & 15);
        __asm__ volatile("sfence" ::: "memory");
        begin(e);
        dispatch(e, e->k_add, args(e, "ppu", pa, px, (uint32_t)M), M / 256, 256);
        r = submit(e);
        gpu += e->last_gpu_seconds;
        for (uint32_t i = 0; i < M && !r; i++) {
            float w = 2.0f * i - 0.5f * (i & 15), ga = a[i];
            if (ga != w) {
                if (!what) what = "stale data in a new submission", first = i, got = ga, want = w;
                bad++;
            }
        }
    }
    for (uint32_t i = 0; i < M; i++) x[i] = was[i];
    __asm__ volatile("sfence" ::: "memory");
    e->next = mark;   // give the buffer back
    if (r) return -1;
    if (what) {
        // (e->error holds 160 bytes: the longest case is ~140)
        fail(e, "GPU self-test failed (second block, %s): %u of %u values wrong, first [%u] = %g, expected %g", what,
             bad, (unsigned)M, first, (double)got, (double)want);
        return -1;
    }
    say("GPU self-test: second block ok (its first %u values read and written by the GPU, 3 dispatches in 2 "
        "submissions, %.3f ms GPU)", (unsigned)M, gpu * 1e3);
    return 0;
}
