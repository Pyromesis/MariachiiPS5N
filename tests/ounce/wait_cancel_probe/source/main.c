// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// PENDING_REAL_SWITCH2_HW_ORACLE:
// D02_WAIT_CANCEL two-address W1 early-vs-in-wait cancellation matrix probe.
// Records observed svcWaitForAddress / svcSignalToAddress / svcCancelSynchronization
// return codes WITHOUT guessing unmeasured Switch 2 hardware ground truth.

#include <switch.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    volatile s32 addr_a;
    volatile s32 addr_b;
    atomic_int entered;
    atomic_int exited;
    Result wait_rc;
    Result cancel_rc;
} CaseCtx;

static void waiter_fn(void *arg) {
    CaseCtx *c = (CaseCtx *)arg;
    atomic_store_explicit(&c->entered, 1, memory_order_release);
    c->wait_rc = svcWaitForAddress((void *)&c->addr_a, ArbitrationType_WaitIfEqual, 0, 50000000LL);
    atomic_store_explicit(&c->exited, 1, memory_order_release);
}

static void waiter_b_fn(void *arg) {
    CaseCtx *c = (CaseCtx *)arg;
    atomic_store_explicit(&c->entered, 1, memory_order_release);
    c->wait_rc = svcWaitForAddress((void *)&c->addr_b, ArbitrationType_WaitIfEqual, 0, 50000000LL);
    atomic_store_explicit(&c->exited, 1, memory_order_release);
}

int main(void) {
    FILE *fp = fopen("sdmc:/wait_cancel_probe.txt", "w");
    if (fp) {
        fprintf(fp, "PENDING_REAL_SWITCH2_HW_ORACLE\n");
    }
    svcOutputDebugString("wait_cancel_probe: PENDING_REAL_SWITCH2_HW_ORACLE", 49);

    // Case 1: Cancel before waiter starts (early cancel on thread handle).
    {
        CaseCtx c = {0};
        Thread t;
        Result rc_c = threadCreate(&t, waiter_fn, &c, NULL, 0x10000, 0x2C, -2);
        if (R_SUCCEEDED(rc_c)) {
            Result pre_cancel = svcCancelSynchronization(t.handle);
            threadStart(&t);
            threadWaitForExit(&t);
            threadClose(&t);
            if (fp) fprintf(fp, "case=early_cancel pre_cancel=0x%x wait_rc=0x%x\n", pre_cancel, c.wait_rc);
        }
    }

    // Case 2: Cancel while actively blocked on addr_a (in-wait cancel).
    {
        CaseCtx c = {0};
        Thread t;
        Result rc_c = threadCreate(&t, waiter_fn, &c, NULL, 0x10000, 0x2C, -2);
        if (R_SUCCEEDED(rc_c)) {
            threadStart(&t);
            while (!atomic_load_explicit(&c.entered, memory_order_acquire)) svcSleepThread(200000);
            svcSleepThread(5000000);
            c.cancel_rc = svcCancelSynchronization(t.handle);
            threadWaitForExit(&t);
            threadClose(&t);
            if (fp) fprintf(fp, "case=in_wait_cancel_a cancel_rc=0x%x wait_rc=0x%x\n", c.cancel_rc, c.wait_rc);
        }
    }

    // Case 3: Two distinct addresses (W1 waiting on addr_a, signal addr_b then cancel W1).
    {
        CaseCtx c = {0};
        Thread t;
        Result rc_c = threadCreate(&t, waiter_fn, &c, NULL, 0x10000, 0x2C, -2);
        if (R_SUCCEEDED(rc_c)) {
            threadStart(&t);
            while (!atomic_load_explicit(&c.entered, memory_order_acquire)) svcSleepThread(200000);
            svcSleepThread(5000000);
            Result sig_b = svcSignalToAddress((void *)&c.addr_b, SignalType_Signal, 1, 1);
            int exited_after_b = atomic_load_explicit(&c.exited, memory_order_acquire);
            c.cancel_rc = svcCancelSynchronization(t.handle);
            threadWaitForExit(&t);
            threadClose(&t);
            if (fp) fprintf(fp, "case=two_addr_sig_b sig_b=0x%x exited_after_b=%d cancel_rc=0x%x wait_rc=0x%x\n",
                            sig_b, exited_after_b, c.cancel_rc, c.wait_rc);
        }
    }

    // Case 4: Two waiters on addr_a & addr_b; signal addr_a with count=1, cancel addr_b waiter.
    {
        CaseCtx ca = {0}, cb = {0};
        Thread ta, tb;
        Result ra = threadCreate(&ta, waiter_fn, &ca, NULL, 0x10000, 0x2C, -2);
        Result rb = threadCreate(&tb, waiter_b_fn, &cb, NULL, 0x10000, 0x2C, -2);
        if (R_SUCCEEDED(ra) && R_SUCCEEDED(rb)) {
            threadStart(&ta);
            threadStart(&tb);
            while (!atomic_load_explicit(&ca.entered, memory_order_acquire) ||
                   !atomic_load_explicit(&cb.entered, memory_order_acquire)) svcSleepThread(200000);
            svcSleepThread(5000000);
            Result sig_a = svcSignalToAddress((void *)&ca.addr_a, SignalType_Signal, 1, 1);
            cb.cancel_rc = svcCancelSynchronization(tb.handle);
            threadWaitForExit(&ta);
            threadWaitForExit(&tb);
            threadClose(&ta);
            threadClose(&tb);
            if (fp) fprintf(fp, "case=two_waiters_sig_a_cancel_b sig_a=0x%x wa_rc=0x%x cb_cancel=0x%x wb_rc=0x%x\n",
                            sig_a, ca.wait_rc, cb.cancel_rc, cb.wait_rc);
        }
    }

    if (fp) {
        fprintf(fp, "PROBE_COMPLETE\n");
        fclose(fp);
    }
    return 0;
}
