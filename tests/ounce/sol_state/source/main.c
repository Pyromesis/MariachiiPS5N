// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT

#include <switch.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Workers 0..4 are already enqueued across WaitForAddress, CondVar, SleepThread,
// Mutex, and kernel Event WaitSynchronization when the checkpoint is written.
// Replaying their original SVCs would break permit/event/mutex semantics and fail.
#define NUM_WORKERS 5
#define PROBE_BYTES 512

static int32_t permits;
static atomic_uint events, done_events, failures;
static Mutex lock;
static CondVar cv;
static Event sync_ev;
static int ready;
static uint32_t *heap;

static void fill_probe(uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)((i * 73u + 19u) ^ 0xA5u);
}

static void worker(void *opaque) {
    const unsigned id = (unsigned)(uintptr_t)opaque;
    const uint32_t marker = heap[2048 * id];
    atomic_fetch_or(&events, 1u << id);
    switch (id) {
        case 0:
            if (svcWaitForAddress(&permits, ArbitrationType_DecrementAndWaitIfLessThan, 1, 1500000000LL))
                atomic_fetch_add(&failures, 1);
            break;
        case 1:
            mutexLock(&lock);
            while (!ready) condvarWait(&cv, &lock);
            mutexUnlock(&lock);
            break;
        case 2:
            svcSleepThread(280000000);
            break;
        case 3:
            mutexLock(&lock);
            mutexUnlock(&lock);
            break;
        case 4: {
            s32 idx = -1;
            Result rc = svcWaitSynchronization(&idx, &sync_ev.revent, 1, 1500000000LL);
            if (R_FAILED(rc) || idx != 0) atomic_fetch_add(&failures, 1);
            break;
        }
    }
    if (marker != (0x51357234u ^ id) || heap[2048 * id] != marker) atomic_fetch_add(&failures, 1);
    atomic_fetch_or(&done_events, 1u << id);
}

static int fail(unsigned line) {
    char buf[128];
    snprintf(buf, sizeof(buf), "Sol state FAIL %u flags %x done %x permits %d",
             line, atomic_load(&events), atomic_load(&done_events), permits);
    svcOutputDebugString(buf, strlen(buf));
    return 1;
}
#define CHECK(test) do { if (!(test)) return fail(__LINE__); } while (0)

int main(void) {
    svcOutputDebugString("Sol state boot", 14);
    heap = calloc(16384, sizeof(*heap));
    CHECK(heap);
    mutexInit(&lock);
    condvarInit(&cv);

    hidInitializeNpad();
    CHECK(R_SUCCEEDED(hidAcquireNpadStyleSetUpdateEventHandle(HidNpadIdType_No2, &sync_ev, false)));
    CHECK(R_SUCCEEDED(eventClear(&sync_ev)));

    uint8_t probe_expected[PROBE_BYTES];
    fill_probe(probe_expected, sizeof(probe_expected));
    {
        FILE *fp = fopen("sdmc:/sol_probe.bin", "wb");
        CHECK(fp != NULL);
        CHECK(fwrite(probe_expected, 1, sizeof(probe_expected), fp) == sizeof(probe_expected));
        CHECK(fflush(fp) == 0);
        CHECK(fclose(fp) == 0);
    }

    Thread threads[NUM_WORKERS];
    const unsigned order[NUM_WORKERS] = {0, 1, 2, 4, 3};
    for (unsigned step = 0; step < NUM_WORKERS; ++step) {
        const unsigned i = order[step];
        if (i == 3) {
            while (atomic_load(&events) != 0x17u || __atomic_load_n(&permits, __ATOMIC_ACQUIRE) != -1)
                svcSleepThread(1000000);
            svcSleepThread(5000000);
            mutexLock(&lock);
        }
        heap[i * 2048] = 0x51357234u ^ i;
        CHECK(!threadCreate(&threads[i], worker, (void *)(uintptr_t)i, NULL, 0x10000, 44, i % 4));
        CHECK(!threadStart(&threads[i]));
    }
    while (!(atomic_load(&events) & (1u << 3))) svcSleepThread(1000000);
    svcSleepThread(5000000);

    // This cancellation is pending across the checkpoint, with no waiter yet.
    Handle self = threadGetCurHandle();
    CHECK(R_SUCCEEDED(svcCancelSynchronization(self)));
    svcOutputDebugString("Sol state ready", 15);
    const uint64_t base = svcGetSystemTick();

    uint64_t in_q[8][2] __attribute__((aligned(16)));
    uint64_t out_q[8][2] __attribute__((aligned(16)));
    for (unsigned r = 0; r < 8; ++r) {
        in_q[r][0] = 0x1122334455667700ULL | (uint64_t)r;
        in_q[r][1] = 0xAABBCCDDEEFF0000ULL | (uint64_t)(r * 17u + 3u);
    }
    memset(out_q, 0, sizeof(out_q));
    const uint32_t test_fpcr = 0x01400000u; // FZ=1, RMode=RP (+Inf)
    const uint32_t test_fpsr = 0x08000015u; // QC | IXC | OFC | IOC
    uint64_t out_fpcr = 0, out_fpsr = 0, svc_rc = 1;

    __asm__ volatile(
        "ldp q0, q1, [%[inq], #0]\n"
        "ldp q2, q3, [%[inq], #32]\n"
        "ldp q4, q5, [%[inq], #64]\n"
        "ldp q6, q7, [%[inq], #96]\n"
        "msr fpcr, %x[infpcr]\n"
        "msr fpsr, %x[infpsr]\n"
        "mov x0, %[ns]\n"
        "svc #0x0b\n"
        "mov %[rc], x0\n"
        "mrs %x[outfpcr], fpcr\n"
        "mrs %x[outfpsr], fpsr\n"
        "stp q0, q1, [%[outq], #0]\n"
        "stp q2, q3, [%[outq], #32]\n"
        "stp q4, q5, [%[outq], #64]\n"
        "stp q6, q7, [%[outq], #96]\n"
        "msr fpcr, xzr\n"
        "msr fpsr, xzr\n"
        : [rc] "=&r"(svc_rc), [outfpcr] "=&r"(out_fpcr), [outfpsr] "=&r"(out_fpsr)
        : [inq] "r"(in_q), [outq] "r"(out_q), [infpcr] "r"((uint64_t)test_fpcr),
          [infpsr] "r"((uint64_t)test_fpsr), [ns] "r"(220000000ULL)
        : "x0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");

    CHECK(svc_rc == 0);
    CHECK((uint32_t)out_fpcr == test_fpcr);
    CHECK((uint32_t)out_fpsr == test_fpsr);
    CHECK(memcmp(out_q, in_q, sizeof(in_q)) == 0);
    CHECK(svcGetSystemTick() > base);
    // WaitSynchronization returns before writing an index on early cancellation.
    // Ounce saves W1 even on error. Check the input address in this process,
    // since its numeric value can differ across independently launched runs.
    int32_t index = -1;
    CHECK(svcWaitSynchronization(&index, &self, 1, 1000000) == 0xec01u);
    CHECK((uint32_t)index == (uint32_t)(uintptr_t)&self);
    CHECK(svcWaitSynchronization(&index, &self, 1, 1000000) == 0xea01u);
    svcOutputDebugString("Sol cancel consumed", 19);
    CHECK(__atomic_load_n(&permits, __ATOMIC_ACQUIRE) == -1);
    CHECK(!svcSignalToAddress(&permits, SignalType_Signal, 0, -1));
    ready = 1;
    condvarWakeAll(&cv);
    mutexUnlock(&lock);
    CHECK(!svcSignalEvent(sync_ev.revent));

    for (unsigned i = 0; i < NUM_WORKERS; i++) {
        CHECK(!threadWaitForExit(&threads[i]));
        threadClose(&threads[i]);
    }
    eventClose(&sync_ev);
    CHECK(!atomic_load(&failures) && atomic_load(&events) == 0x1Fu && atomic_load(&done_events) == 0x1Fu);

    // Re-open SM/FS/SDMC in the fresh process when IpcHle handle tables are not yet wired to FsBackend.
    fsdevUnmountAll();
    fsExit();
    smExit();
    CHECK(R_SUCCEEDED(smInitialize()));
    CHECK(R_SUCCEEDED(fsInitialize()));
    CHECK(R_SUCCEEDED(fsdevMountSdmc()));

    {
        uint8_t probe_got[PROBE_BYTES];
        FILE *fp = fopen("sdmc:/sol_probe.bin", "rb");
        CHECK(fp != NULL);
        CHECK(fseek(fp, 0, SEEK_END) == 0);
        CHECK(ftell(fp) == (long)sizeof(probe_expected));
        CHECK(fseek(fp, 0, SEEK_SET) == 0);
        CHECK(fread(probe_got, 1, sizeof(probe_got), fp) == sizeof(probe_got));
        CHECK(fclose(fp) == 0);
        CHECK(memcmp(probe_got, probe_expected, sizeof(probe_expected)) == 0);
    }

    {
        AudioRendererConfig acfg = {
            .output_rate = AudioRendererOutputRate_48kHz,
            .num_voices = 4,
            .num_effects = 0,
            .num_sinks = 1,
            .num_mix_objs = 1,
            .num_mix_buffers = 2,
        };
        CHECK(R_SUCCEEDED(audrenInitialize(&acfg)));
        u32 aud_state = 99u;
        CHECK(R_SUCCEEDED(audrenGetState(&aud_state)));
        CHECK(aud_state == 1u);
        audrenExit();
    }

    free(heap);
    svcOutputDebugString("Sol state PASS", 14);
    return 0;
}
