// Secondary direct-memory pool (/dev/dmem0) bridge (chat/ext_mem.h).
// Overrides the weak stubs in chat/ext_mem.c when linked via GARLIC_EXT_OBJ for PS4;
// compiles to an empty translation unit on host tests.
//
// Summary of operation:
//  1. Checks /data/garlic_nodmem0.txt (manual opt-out), /data/garlic_ext_mb.txt (size override),
//     and runtime SDK service availability (syscall 500).
//  2. Enters temporary system credential scope, reclaims any idle budget left by an earlier
//     terminated session (matched by VMEM tag and 0 bytes in use), queries /dev/dmem0 free space,
//     and selects up to 512 MiB while keeping >= 192 MiB free in dmem0 (256 MiB free at 512 MiB).
//  3. Creates a minimal PTYPE_MINI_APP budget and starts a background worker process via
//     rfork(RFPROC | RFCFDG | RFMEM) before video_init / SceGnmDriver initialize. The worker attaches
//     the budget, reserves WC_GARLIC pages via IOCTL_DMEM_ALLOC_MINI (0xC0288010) on /dev/dmem0,
//     maps them with sys_mmap(prot=0x33, 2 MiB aligned) into the shared vmspace, and sleeps polling
//     getppid() without calling SYS_exit while the parent is alive (keeping SceGnmDriver queues intact).
//  4. Leaves system credential scope (verifying non-zero uid), checks sceKernelVirtualQuery (direct
//     memory, prot 0x33, WC_GARLIC, < 40-bit GPU address) and CPU read/write coherency, and returns
//     the block to the engine. (Boot crash guard is managed by chat/main.c around startup.)

#include "ext_mem.h"

#if defined(__FreeBSD__)

#include <orbis/libkernel.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

__attribute__((weak)) void say(const char* fmt, ...);

typedef uint64_t u64;
typedef int64_t  i64;

static inline u64 ext_sc6_raw(i64 n, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f, unsigned char* cf_out) {
    u64 ret;
    unsigned char cf;
    register i64 r10 __asm__("r10") = d;
    register i64 r8  __asm__("r8")  = e;
    register i64 r9  __asm__("r9")  = f;
    __asm__ volatile("clc; syscall; setc %1"
                     : "=a"(ret), "=r"(cf)
                     : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    if (cf_out) *cf_out = cf;
    return ret;
}

static inline i64 ext_sc6(i64 n, i64 a, i64 b, i64 c, i64 d, i64 e, i64 f) {
    unsigned char cf = 0;
    u64 r = ext_sc6_raw(n, a, b, c, d, e, f, &cf);
    return cf ? -(i64)r : (i64)r;
}

#define SC_INDIRECT      0
#define SC_EXIT          1
#define SC_READ          3
#define SC_WRITE         4
#define SC_OPEN          5
#define SC_CLOSE         6
#define SC_UNLINK        10
#define SC_GETPID        20
#define SC_GETUID        24
#define SC_GETPPID       39
#define SC_IOCTL         54
#define SC_MUNMAP        73
#define SC_FSYNC         95
#define SC_NANOSLEEP     240
#define SC_RFORK         251
#define SC_MMAP          477
#define SC_SYS_SDK       500
#define SC_BUDGET_CREATE 568
#define SC_BUDGET_DELETE 569
#define SC_BUDGET_GET    570
#define SC_BUDGET_SET    571

#define RFPROC  (1 << 4)
#define RFMEM   (1 << 5)
#define RFCFDG  (1 << 12)

#define SDK_CMD_VERSION    0
#define SDK_CMD_CRED_ENTER 2
#define SDK_CMD_CRED_LEAVE 3

#define IOCTL_DMEM_AVAIL      0xC0208016l
#define IOCTL_DMEM_ALLOC_MINI 0xC0288010l
#define IOCTL_DMEM_RELEASE    0x80108002l

#define EXT_DMEM0_POOL_BYTES  (768ull << 20)
#define EXT_GUARD_MIN_BYTES   (192ull << 20)
#define EXT_TAG_VMEM_LIMIT    ((8ull << 20) + 0x4000ull)

#define PATH_NODMEM0   "/data/garlic_nodmem0.txt"
#define PATH_SIZE_MB   "/data/garlic_ext_mb.txt"

struct dmem_avail_req   { u64 start, end, align, size; };
struct dmem_alloc_req   { u64 start, end, len, align; uint32_t mtype, pad; };
struct dmem_release_req { u64 start, len; };
struct budget_entry     { int resid, attr; u64 limit, used; };
struct ktimespec        { i64 tv_sec, tv_nsec; };

struct ext_state {
    int spawned;
    int active;
    i64 parent_pid;
    i64 mini_bid;
    volatile i64 rc_set;
    volatile i64 rc_alloc;
    volatile u64 map_addr;
    volatile i64 rc_munmap;
    volatile i64 rc_release;
    struct dmem_alloc_req req;
    volatile int open_gate; // 0: ready, 1: worker entered open, -1: parent cancelled on timeout
    volatile int phase;
    volatile int cmd;
    volatile int cmd_done;
};

static _Alignas(16) uint8_t g_ext_stack[65536];
static struct ext_state g_ext;

__attribute__((naked)) static i64 ext_spawn_worker(struct ext_state* ctx, void* stack_top, int (*fn)(struct ext_state*)) {
    __asm__ volatile(
        "pushq %%rbx\n\t"
        "pushq %%r12\n\t"
        "pushq %%r13\n\t"
        "movq %%rdi, %%rbx\n\t"
        "movq %%rsi, %%r12\n\t"
        "movq %%rdx, %%r13\n\t"
        "movl $0x1030, %%edi\n\t" // RFPROC | RFCFDG | RFMEM
        "movl $251, %%eax\n\t"    // SC_RFORK
        "clc\n\t"
        "syscall\n\t"
        "jb 2f\n\t"
        "testl %%edx, %%edx\n\t"
        "jnz 1f\n\t"
        "popq %%r13\n\t"
        "popq %%r12\n\t"
        "popq %%rbx\n\t"
        "ret\n\t"
        "1:\n\t"
        "andq $-16, %%r12\n\t"
        "movq %%r12, %%rsp\n\t"
        "movq %%rbx, %%rdi\n\t"
        "call *%%r13\n\t"
        "movl %%eax, %%edi\n\t"
        "movl $1, %%eax\n\t"      // SC_EXIT
        "syscall\n\t"
        "ud2\n\t"
        "2:\n\t"
        "negq %%rax\n\t"
        "popq %%r13\n\t"
        "popq %%r12\n\t"
        "popq %%rbx\n\t"
        "ret\n\t"
        ::: "memory"
    );
}

// Runs in shared VM (RFMEM) with isolated FD table (RFCFDG): raw syscalls only, no libc or TLS access.
// Stays asleep until parent_pid exits so SceGnmDriver queues on the shared vmspace remain active.
__attribute__((noinline, no_stack_protector))
static int ext_worker_fn(struct ext_state* c) {
    static const char dev_dmem0[] = "/dev/dmem0";
    i64 fd = -1;
    int allocated = 0;

    if (__sync_bool_compare_and_swap(&c->open_gate, 0, 1)) {
        c->rc_set = ext_sc6(SC_BUDGET_SET, c->mini_bid, 0, 0, 0, 0, 0);
        fd = (c->rc_set == 0) ? ext_sc6(SC_OPEN, (i64)dev_dmem0, 2 /* O_RDWR */, 0, 0, 0, 0) : -1;
    }

    if (fd >= 0) {
        c->rc_alloc = ext_sc6(SC_IOCTL, fd, IOCTL_DMEM_ALLOC_MINI, (i64)&c->req, 0, 0, 0);
        if (c->rc_alloc == 0) {
            allocated = 1;
            unsigned char cf = 0;
            u64 m = ext_sc6_raw(SC_MMAP, 0, (i64)c->req.len, 0x33, 0x15000001, fd, (i64)c->req.start, &cf);
            if (cf != 0) {
                m = ext_sc6_raw(SC_MMAP, 0, (i64)c->req.len, 0x33, 0x0001, fd, (i64)c->req.start, &cf);
            }
            if (cf == 0 && m != 0) {
                c->map_addr = m;
            } else {
                struct dmem_release_req rel = { c->req.start, c->req.len };
                ext_sc6(SC_IOCTL, fd, IOCTL_DMEM_RELEASE, (i64)&rel, 0, 0, 0);
                ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
                fd = -1;
                allocated = 0;
            }
        } else {
            ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
            fd = -1;
        }
    }

    __sync_synchronize();
    c->phase = 1;

    struct ktimespec ts = {0, 25000000}; // 25 ms
    for (;;) {
        if (ext_sc6(SC_GETPPID, 0, 0, 0, 0, 0, 0) != c->parent_pid) break;
        if (c->cmd == 1) {
            if (c->map_addr) {
                c->rc_munmap = ext_sc6(SC_MUNMAP, (i64)c->map_addr, (i64)c->req.len, 0, 0, 0, 0);
                c->map_addr = 0;
            }
            if (allocated && fd >= 0) {
                struct dmem_release_req rel = { c->req.start, c->req.len };
                c->rc_release = ext_sc6(SC_IOCTL, fd, IOCTL_DMEM_RELEASE, (i64)&rel, 0, 0, 0);
                allocated = 0;
            }
            if (fd >= 0) {
                ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
                fd = -1;
            }
            c->cmd = 0;
            __sync_synchronize();
            c->cmd_done = 1;
        }
        ext_sc6(SC_NANOSLEEP, (i64)&ts, 0, 0, 0, 0, 0);
    }

    if (allocated && fd >= 0) {
        struct dmem_release_req rel = { c->req.start, c->req.len };
        ext_sc6(SC_IOCTL, fd, IOCTL_DMEM_RELEASE, (i64)&rel, 0, 0, 0);
    }
    if (fd >= 0) ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
    return 0;
}

static int ext_file_exists(const char* path) {
    i64 fd = ext_sc6(SC_OPEN, (i64)path, 0 /* O_RDONLY */, 0, 0, 0, 0);
    if (fd < 0) return 0;
    ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
    return 1;
}

static int ext_read_override_mb(void) {
    i64 fd = ext_sc6(SC_OPEN, (i64)PATH_SIZE_MB, 0, 0, 0, 0, 0);
    if (fd < 0) return -1;
    char buf[32] = {0};
    i64 n = ext_sc6(SC_READ, fd, (i64)buf, (i64)sizeof(buf) - 1, 0, 0, 0);
    ext_sc6(SC_CLOSE, fd, 0, 0, 0, 0, 0);
    if (n <= 0) return -1;
    return atoi(buf);
}

// Scans kernel budget slots directly (bid = (gen << 13) | slot) and reclaims any idle
// budget created by an earlier session (identified by EXT_TAG_VMEM_LIMIT and 0 bytes in use),
// without needing a tracking file in /data (which test cleanup scripts may delete).
static void ext_reclaim_prev_budget(void) {
    struct budget_entry e[16];
    for (int slot = 0; slot < 16; slot++) {
        for (int gen = 0; gen < 4096; gen++) {
            i64 bid = ((i64)gen << 13) | slot;
            int cnt = 16;
            if (ext_sc6(SC_BUDGET_GET, bid, (i64)e, (i64)&cnt, 0, 0, 0) != 0) continue;
            u64 dmem_used = ~0ull, vmem_lim = 0;
            for (int i = 0; i < cnt && i < 16; i++) {
                if (e[i].resid == 1) dmem_used = e[i].used;
                if (e[i].resid == 2) vmem_lim  = e[i].limit;
            }
            if (vmem_lim == EXT_TAG_VMEM_LIMIT && dmem_used == 0) {
                ext_sc6(SC_BUDGET_DELETE, bid, 0, 0, 0, 0, 0);
            }
            break; // at most one live generation per slot
        }
    }
}

static int ext_vq_valid(const void* ptr) {
    OrbisKernelVirtualQueryInfo vq;
    memset(&vq, 0, sizeof(vq));
    if (sceKernelVirtualQuery(ptr, 0, &vq, sizeof(vq)) != 0) return 0;
    return vq.isDirectMemory == 1 && vq.unk04 == 0x33 && vq.unk05 == 3;
}

static int ext_release_locked(void) {
    g_ext.rc_munmap  = -1;
    g_ext.rc_release = -1;
    g_ext.cmd_done   = 0;
    __sync_synchronize();
    g_ext.cmd = 1;
    struct ktimespec ts = {0, 5000000}; // 5 ms
    for (int w = 0; w < 200 && !g_ext.cmd_done; w++) {
        ext_sc6(SC_NANOSLEEP, (i64)&ts, 0, 0, 0, 0, 0);
    }
    __sync_synchronize();
    if (!g_ext.cmd_done || g_ext.rc_munmap != 0 || g_ext.rc_release != 0) {
        if (say) say("ext_mem: close incomplete (done=%d munmap=%lld rel=%lld)",
                     g_ext.cmd_done, (long long)g_ext.rc_munmap, (long long)g_ext.rc_release);
        return -1;
    }
    g_ext.active = 0;
    return 0;
}

void ext_mem_open(void** ext_addr, uint64_t* ext_size) {
    *ext_addr = NULL;
    *ext_size = 0;

    if (g_ext.spawned) return;

    if (ext_file_exists(PATH_NODMEM0)) {
        if (say) say("ext_mem: disabled by %s", PATH_NODMEM0);
        return;
    }

    int ovr_mb = ext_read_override_mb();
    if (ovr_mb == 0) {
        if (say) say("ext_mem: disabled by %s = 0", PATH_SIZE_MB);
        return;
    }

    // Runtime SDK version query returns version (e.g. 0x100) directly in %rax with CF=1.
    unsigned char cf = 0;
    u64 sdk_ver = ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_VERSION, 0, 0, 0, 0, &cf);
    if (sdk_ver < 0x100 || sdk_ver > 0x10000) {
        if (say) say("ext_mem: runtime SDK interface not available");
        return;
    }

    uint8_t cred_ctx[256];
    memset(cred_ctx, 0, sizeof(cred_ctx));
    if (ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_ENTER, (i64)cred_ctx, 0, 0, 0, &cf) != 0 || cf != 0) {
        if (say) say("ext_mem: credential scope enter failed");
        return;
    }

    ext_reclaim_prev_budget();

    u64 largest_free = 0;
    i64 fd0 = ext_sc6(SC_OPEN, (i64)"/dev/dmem0", 0 /* O_RDONLY */, 0, 0, 0, 0);
    if (fd0 >= 0) {
        struct dmem_avail_req a = {0, EXT_DMEM0_POOL_BYTES, 2ull << 20, 0};
        if (ext_sc6(SC_IOCTL, fd0, IOCTL_DMEM_AVAIL, (i64)&a, 0, 0, 0) == 0) {
            largest_free = a.size;
        }
        ext_sc6(SC_CLOSE, fd0, 0, 0, 0, 0, 0);
    }

    u64 want_bytes = 0;
    if (ovr_mb > 0) {
        u64 b = ((u64)(unsigned)ovr_mb & ~1ull) << 20;
        if (b >= (64ull << 20) && b <= (576ull << 20) && largest_free >= b + EXT_GUARD_MIN_BYTES) {
            want_bytes = b;
        }
    } else {
        static const unsigned tiers_mb[] = {512, 448, 384, 320};
        for (unsigned i = 0; i < sizeof(tiers_mb) / sizeof(tiers_mb[0]); i++) {
            u64 b = (u64)tiers_mb[i] << 20;
            if (largest_free >= b + EXT_GUARD_MIN_BYTES) {
                want_bytes = b;
                break;
            }
        }
    }

    if (!want_bytes) {
        ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
        if (say) say("ext_mem: dmem0 largest free %u MiB (keeping >= 192 MiB free; skipping)",
                     (unsigned)(largest_free >> 20));
        return;
    }

    struct budget_entry tmpl[16], prev[16];
    memset(tmpl, 0, sizeof(tmpl));
    memset(prev, 0, sizeof(prev));
    int cnt = 16;
    i64 mini_bid = -1;
    if (ext_sc6(SC_BUDGET_GET, -3 /* MINI_APP */, (i64)tmpl, (i64)&cnt, 0, 0, 0) == 0 && cnt > 0 && cnt <= 12) {
        for (int i = 0; i < cnt; i++) {
            int r = tmpl[i].resid;
            if (r == 1)      tmpl[i].limit = want_bytes;
            else if (r == 2) tmpl[i].limit = EXT_TAG_VMEM_LIMIT;
            else if (r == 3) tmpl[i].limit = 0;
            else if (r >= 5 && tmpl[i].limit > 8) tmpl[i].limit = 8;
        }
        mini_bid = ext_sc6(SC_BUDGET_CREATE, (i64)"garlic_ext", 1 /* PTYPE_MINI_APP */, (i64)tmpl, cnt, (i64)prev, 0);
    }

    if (mini_bid < 0) {
        ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
        if (say) say("ext_mem: budget creation declined (%lld)", (long long)mini_bid);
        return;
    }

    memset(&g_ext, 0, sizeof(g_ext));
    g_ext.parent_pid = ext_sc6(SC_GETPID, 0, 0, 0, 0, 0, 0);
    g_ext.mini_bid   = mini_bid;
    g_ext.rc_set     = -1;
    g_ext.rc_alloc   = -1;
    g_ext.req.start  = 0;
    g_ext.req.end    = EXT_DMEM0_POOL_BYTES;
    g_ext.req.len    = want_bytes;
    g_ext.req.align  = 2ull << 20;
    g_ext.req.mtype  = 3; // WC_GARLIC

    i64 cpid = ext_spawn_worker(&g_ext, g_ext_stack + sizeof(g_ext_stack), ext_worker_fn);
    if (cpid <= 0) {
        ext_sc6(SC_BUDGET_DELETE, mini_bid, 0, 0, 0, 0, 0);
        ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
        if (say) say("ext_mem: worker spawn failed (%lld)", (long long)cpid);
        return;
    }
    g_ext.spawned = 1;

    struct ktimespec ts = {0, 1000000}; // 1 ms
    for (int w = 0; w < 10000 && g_ext.phase == 0; w++) {
        ext_sc6(SC_NANOSLEEP, (i64)&ts, 0, 0, 0, 0, 0);
    }
    if (g_ext.phase == 0 && !__sync_bool_compare_and_swap(&g_ext.open_gate, 0, -1)) {
        while (g_ext.phase == 0) {
            ext_sc6(SC_NANOSLEEP, (i64)&ts, 0, 0, 0, 0, 0);
        }
    }
    __sync_synchronize();

    // Always restore normal credentials before running userland checks or returning.
    ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
    i64 uid_now = ext_sc6(SC_GETUID, 0, 0, 0, 0, 0, 0);

    uint8_t* p = (uint8_t*)(uintptr_t)g_ext.map_addr;
    int ok = (uid_now != 0 && p != NULL &&
              ((uintptr_t)p + want_bytes) <= (1ull << 40) &&
              ext_vq_valid(p) &&
              ext_vq_valid(p + want_bytes - 16384));

    if (ok) {
        volatile uint64_t* q0 = (volatile uint64_t*)p;
        volatile uint64_t* qm = (volatile uint64_t*)(p + (want_bytes >> 1));
        volatile uint64_t* qe = (volatile uint64_t*)(p + want_bytes - 8);
        *q0 = 0x1122334455667788ull;
        *qm = 0x99aabbccddeeff00ull;
        *qe = 0xa5a55a5af00f0ff0ull;
        __asm__ volatile("sfence" ::: "memory");
        ok = (*q0 == 0x1122334455667788ull &&
              *qm == 0x99aabbccddeeff00ull &&
              *qe == 0xa5a55a5af00f0ff0ull);
        *q0 = 0; *qm = 0; *qe = 0;
        __asm__ volatile("sfence" ::: "memory");
    }

    if (!ok) {
        if (g_ext.phase != 0) {
            memset(cred_ctx, 0, sizeof(cred_ctx));
            if (ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_ENTER, (i64)cred_ctx, 0, 0, 0, &cf) == 0 && cf == 0) {
                ext_release_locked();
                ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
            }
        }
        if (say) say("ext_mem: validation failed (rc_set=%lld rc_alloc=%lld addr=%p uid=%lld)",
                     (long long)g_ext.rc_set, (long long)g_ext.rc_alloc, (void*)p, (long long)uid_now);
        return;
    }

    g_ext.active = 1;
    if (say) say("ext_mem: %u MiB WC_GARLIC mapped at %p (dmem0 free before: %u MiB)",
                 (unsigned)(want_bytes >> 20), (void*)p, (unsigned)(largest_free >> 20));
    *ext_addr = p;
    *ext_size = want_bytes;
}

void ext_mem_close(void* ext_addr, uint64_t ext_size) {
    if (!g_ext.active || !ext_addr || (u64)(uintptr_t)ext_addr != g_ext.map_addr || ext_size != g_ext.req.len) {
        return;
    }
    uint8_t cred_ctx[256];
    memset(cred_ctx, 0, sizeof(cred_ctx));
    unsigned char cf = 0;
    if (ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_ENTER, (i64)cred_ctx, 0, 0, 0, &cf) == 0 && cf == 0) {
        ext_release_locked();
        ext_sc6_raw(SC_INDIRECT, SC_SYS_SDK, SDK_CMD_CRED_LEAVE, (i64)cred_ctx, 0, 0, 0, &cf);
    }
}

#else
typedef int ext_mem_ps4_unused_tu;
#endif
