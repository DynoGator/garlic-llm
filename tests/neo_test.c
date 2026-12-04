// Host test for chat/neo.h, the PS4 Pro in Neo mode: the direct memory the engine looks for, by model and package, on
// a base PS4 and on a Pro, with the Pro mode on or off in Settings; and whether the engine works as on a Pro.
// The numbers follow chat/mem/mem_param.c: 5248 - (flexible + 64) MiB of direct memory on a base PS4, and with its
// extended memory 1 5888 - (flexible + 64) on a Pro in Neo mode (measured with 64 MiB of flexible memory: 5120 and
// 5760; 5504 on the Pro without extended memory 1). With no declaration (1.20, the 4B): 4608 MiB on a base PS4, 5120 on
// a Pro in Neo mode, where 1.20's block was 4704 MiB (4736 less the margin of 32).
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -I chat tests/neo_test.c -o build/neo_test.exe && build/neo_test.exe
#include <stdio.h>

#include "neo.h"

static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)

static uint64_t base_mib(int flex) { return flex < 0 ? 4608 : 5248 - (uint64_t)(flex + 64); }   // (-1: no declaration)
static uint64_t pro_mib(int flex) { return flex < 0 ? 5120 : 5888 - (uint64_t)(flex + 64); }

int main(void) {
    // the builds: the 9B (448 MiB of flexible memory), the package with both (112, its 9B and 27B), the 27B alone
    // (64, --lean --flex=64), the 4B and 1.20 (no declaration)
    static const struct {
        const char* what;
        int flex, t27;
        uint64_t base_top, pro_top;   // the MiB the engine looks for on a base PS4 / a Pro in Neo mode
    } b[] = {
        {"9B", 448, 0, 4736, 4864},
        {"both, the 9B", 112, 0, 5072, 5200},
        {"both, the 27B", 112, 1, 5072, 5712},
        {"27B", 64, 1, 5120, 5760},
        {"27B, default flexible memory", 96, 1, 5088, 5728},
        {"4B / 1.20", -1, 0, 4608, 4736},
    };
    for (int i = 0; i < (int)(sizeof(b) / sizeof(b[0])); i++) {
        uint64_t base = base_mib(b[i].flex), pro = pro_mib(b[i].flex);
        CHECK(base == b[i].base_top);
        CHECK(neo_top_mib(base, 0, b[i].t27) == b[i].base_top);   // a base PS4 (or a Pro in its base mode): all of it
        CHECK(neo_top_mib(pro, 1, b[i].t27) == b[i].pro_top);
        // never less than a base PS4 gives the same program; the 9B and the 4B leave room for the program's own block
        // (NEO_EXTRA_MIB) or look for NEO_CAP_MIB, the 27B takes all
        CHECK(neo_top_mib(pro, 1, b[i].t27) >= base);
        CHECK(b[i].t27 ? neo_top_mib(pro, 1, 1) == pro
                       : neo_top_mib(pro, 1, 0) + NEO_EXTRA_MIB <= pro || neo_top_mib(pro, 1, 0) == NEO_CAP_MIB);
        // with the program's own block taken, the engine's is 128 MiB more than a base PS4's (extended memory 1)
        if (b[i].flex >= 0) CHECK(pro - NEO_EXTRA_MIB == base + 128);
        printf("%-30s base PS4 %4u MiB, PS4 Pro %4u of %4u MiB\n", b[i].what, (unsigned)neo_top_mib(base, 0, b[i].t27),
               (unsigned)neo_top_mib(pro, 1, b[i].t27), (unsigned)pro);
    }
    // as measured on a PS4 Pro with the 27B's declaration (64 MiB of flexible memory): 5760 MiB
    CHECK(pro_mib(64) == 5760);
    // 1.20 on a Pro in Neo mode: a block of 4704 MiB (4736 less the margin of 32), as measured
    CHECK(neo_top_mib(5120, 1, 0) - 32 == 4704);
    // the Pro mode off in Settings changes how the engine works, not its memory: neo_top_mib takes the system's mode
    CHECK(neo_engine(1, 0) == 1 && neo_engine(1, 1) == 0 && neo_engine(0, 0) == 0 && neo_engine(0, 1) == 0);
    // (odd sizes: the 2 MiB steps of reserve_garlic round down after; a tiny one is not raised to the cap)
    CHECK(neo_top_mib(4000, 1, 0) == 4000 && neo_top_mib(100, 1, 0) == 100 && neo_top_mib(5249, 1, 0) == 4737);
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
