// The dictation model's loading steps (engine.c includes this; tests/asr_lend_test.c too): its tensors' addresses, the
// index and the vocabulary (asr_open), the weights file's parts read into place (asr_read) and the work memory
// (asr_work). asr_init (engine.c) takes them in a row; the 27B's dictation on demand (engine_asr27.inc) takes them
// with the weights in several parts.

static const AsrTensor* at(Engine* e, const char* name) {
    for (uint32_t i = 0; i < e->asr.nt; i++)
        if (!strcmp(e->asr.t[i].name, name)) return &e->asr.t[i];
    return NULL;
}

static uint64_t AW(Engine* e, const char* name) {
    const AsrTensor* t = at(e, name);
    return t ? asr_part_addr(e->asr.part, e->asr.n_part, t->off) : 0;
}

static uint64_t AWf(Engine* e, const char* fmt, int i) {
    char n[32];
    snprintf(n, sizeof(n), fmt, i);
    return AW(e, n);
}

static float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, ex = (h >> 10) & 31, m = h & 1023, f;
    if (ex == 31)
        f = s | 0x7F800000u | m << 13;
    else if (ex)
        f = s | (ex + 112) << 23 | m << 13;
    else if (!m)
        f = s;
    else {   // subnormal
        ex = 113;
        while (!(m & 1024)) m <<= 1, ex--;
        f = s | ex << 23 | (m & 1023) << 13;
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}

static void asr_free(Asr* a) {
    free(a->t), free(a->vocab), free(a->piece), free(a->mel);
    a->t = NULL, a->vocab = NULL, a->piece = NULL, a->mel = NULL;
}

// asr_init's first step: the index and the vocabulary, in system RAM. 0, or -1 with nothing kept.
static int asr_open(Engine* e, const char* dir, int model, int prompt) {
    Asr* a = &e->asr;
    memset(a, 0, sizeof(*a));
    int nm = model == ASR_NEMOTRON;
    a->kind = nm ? ASR_NEMOTRON : ASR_PARAKEET;
    a->prompt = prompt >= 0 && prompt < 128 ? prompt : 0;
    a->n_vocab = nm ? 13088 : 8193;   // the blank is the last
    a->blank = a->n_vocab - 1;
    a->n_dur = nm ? 0 : 5;
    char path[256];
    size_t size;
    snprintf(path, sizeof(path), "%s/%s", dir, nm ? "asr_nm.idx" : "asr.idx");
    uint8_t* d = read_file(path, &size);
    if (!d || memcmp(d, nm ? "NASR" : "PASR", 4)) {
        free(d);
        return -1;
    }
    memcpy(&a->nt, d + 4, 4);
    memcpy(a->path, d + 8, 128);
    a->path[128] = 0;
    weights_locate(a->path);
    memcpy(&a->size, d + 136, 8);
    a->t = calloc(a->nt, sizeof(AsrTensor));
    for (uint32_t i = 0; i < a->nt; i++) {
        const uint8_t* r = d + 144 + i * 64;
        memcpy(a->t[i].name, r, 32);
        a->t[i].name[31] = 0;
        memcpy(&a->t[i].off, r + 32, 8);
        memcpy(&a->t[i].size, r + 40, 8);
        memcpy(&a->t[i].rows, r + 48, 4);
        memcpy(&a->t[i].cols, r + 52, 4);
        memcpy(&a->t[i].scales, r + 56, 8);
    }
    free(d);
    // no memory is taken unless the whole weights file is there (else the caller may try the other model)
    int wf = open(a->path, O_RDONLY);
    off_t wlen = wf >= 0 ? lseek(wf, 0, SEEK_END) : -1;
    if (wf >= 0) close(wf);
    if (wlen < (off_t)a->size) {
        say("asr: %s missing or incomplete", a->path);
        asr_free(a);
        return -1;
    }
    snprintf(path, sizeof(path), "%s/%s", dir, nm ? "asr_nm_vocab.bin" : "asr_vocab.bin");
    a->vocab = read_file(path, &size);
    if (!a->vocab || memcmp(a->vocab, "PVOC", 4)) {
        asr_free(a);
        return -1;
    }
    memcpy(&a->n_pieces, a->vocab + 4, 4);
    a->piece = malloc(a->n_pieces * sizeof(uint32_t));
    for (uint32_t i = 0, o = 8; i < a->n_pieces; i++) {
        a->piece[i] = o;
        o += 2 + (a->vocab[o] | a->vocab[o + 1] << 8);
    }

    return 0;
}

static uint64_t asr_bump(uint64_t* cur, uint64_t hi, uint64_t size) {   // (as gpu_alloc, between two addresses)
    uint64_t at = (*cur + 255) & ~255ull;
    if (at + size > hi) return 0;
    *cur = at + size;
    return at;
}

// The weights file's parts read into place (a->part). 0, or -1; with *stop set it gives up between two reads.
static int asr_read(Asr* a, volatile int* stop) {
    int f = open(a->path, O_RDONLY);
    if (f < 0) return -1;
    int ok = 1;
    for (int i = 0; ok && i < a->n_part; i++) {
        uint64_t size = a->part[i].end - a->part[i].off, done = 0;
        ok = lseek(f, (off_t)a->part[i].off, SEEK_SET) >= 0;
        while (ok && done < size && !(stop && *stop)) {
            uint64_t n = size - done < (32ull << 20) ? size - done : 32ull << 20;
            ssize_t r = read(f, (uint8_t*)(uintptr_t)a->part[i].addr + done, n);
            if (r <= 0) break;
            done += r;
        }
        ok = ok && done == size;
    }
    close(f);
    return ok ? 0 : -1;
}

// The filter bank's copy and the work memory for a->max_frames frames, between the addresses lo and hi (the weights
// are in place). 0, or -1 without room; *end: where it ends.
static int asr_work(Engine* e, uint64_t lo, uint64_t hi, uint64_t* end) {
    Asr* a = &e->asr;
    int nm = a->kind == ASR_NEMOTRON;
    uint64_t cur = lo;
    a->mel = malloc(128 * 257 * 4);
    if (!a->mel || !AW(e, "mel")) return -1;
    memcpy(a->mel, (void*)(uintptr_t)AW(e, "mel"), 128 * 257 * 4);

    uint32_t MF = a->max_frames;
    uint64_t T2max = 2ull * MF + 2;
    a->sub_a = asr_bump(&cur, hi, T2max * 32 * 256 * 4);      // conv1+dw1 out, then dw2 out; then the encoder buffers
    a->sub_b = asr_bump(&cur, hi, T2max * 32 * 256 * 4);      // pw1 out, then pw2 out
    a->mel_in = asr_bump(&cur, hi, (8ull * MF + 16) * 128 * 4);
    a->pe = asr_bump(&cur, hi, 2ull * MF * 1024 * 4);
    if (!a->pe) return -1;
    a->ws_begin = a->sub_a, a->ws_end = a->pe + 2ull * MF * 1024 * 4;
    if (nm) {
        // the same work memory, laid out for Nemotron: its subsampling maps have 33 frequency bins (Parakeet's 32),
        // but it needs no positional rows (pe)
        uint64_t sub = (2ull * MF * 33 * 256 * 4 + 255) & ~255ull;
        a->sub_a = a->ws_begin;
        a->sub_b = a->sub_a + sub;
        a->mel_in = a->sub_b + sub;
        a->pe = 0;
        if (a->mel_in + (8ull * MF + 16) * 128 * 4 > a->ws_end) return -1;
    }
    uint64_t p = a->sub_a;
    a->x = p, p += MF * 1024 * 4;
    a->h = p, p += MF * 1024 * 4;
    a->f = p, p += MF * 4096 * 4;
    a->qkv = p, p += MF * 3072 * 4;
    a->r = p, p += 2ull * MF * 1024 * 4;
    a->att = p, p += MF * 1024 * 4;
    a->g2 = p, p += MF * 2048 * 4;
    a->g = p, p += MF * 1024 * 4;
    a->encp = p;
    a->xh0 = asr_bump(&cur, hi, 1280 * 4);
    a->xh1 = asr_bump(&cur, hi, 1280 * 4);
    a->c0 = asr_bump(&cur, hi, 640 * 4);
    a->c1 = asr_bump(&cur, hi, 640 * 4);
    a->gates = asr_bump(&cur, hi, 2560 * 4);
    a->dec = asr_bump(&cur, hi, 640 * 4);
    a->jin = asr_bump(&cur, hi, 640 * 4);
    a->logits = asr_bump(&cur, hi, (nm ? 13120 : 8256) * 4);
    a->res = asr_bump(&cur, hi, 256);
    a->dummy = asr_bump(&cur, hi, 640 * 4);
    if (!a->dummy) return -1;
    if (nm) {   // the prompt projector's bias for the language (the file has it in fp16 for each of the 128 prompts)
        a->pbias = asr_bump(&cur, hi, 2048 * 4);
        const uint16_t* src = (const uint16_t*)(uintptr_t)AW(e, "prompt_b");
        if (!a->pbias || !src) return -1;
        for (int i = 0; i < 2048; i++) ((float*)(uintptr_t)a->pbias)[i] = half_to_float(src[a->prompt * 2048 + i]);
    }
    *end = cur;
    return 0;
}
