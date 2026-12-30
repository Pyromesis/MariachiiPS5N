// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// PENDING_REAL_SWITCH2_HW_ORACLE:
// Probes hid service command 109 (revision-aware activation & lifecycle) via raw CMIF
// WITHOUT asserting unmeasured Switch 2 hardware ground truth.

#include <switch.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static Result dispatch_hid_cmd109(Service *srv, u64 aruid, u32 revision) {
    const struct {
        u32 revision;
        u32 pad;
        u64 aruid;
    } in = {
        .revision = revision,
        .pad = 0,
        .aruid = aruid,
    };
    return serviceDispatchIn(srv, 109, in, .in_send_pid = true);
}

int main(void) {
    FILE *fp = fopen("sdmc:/hid_cmd109_probe.txt", "w");
    if (fp) fprintf(fp, "PENDING_REAL_SWITCH2_HW_ORACLE\n");
    svcOutputDebugString("hid_cmd109_probe: PENDING_REAL_SWITCH2_HW_ORACLE", 48);

    Result init_rc = hidInitialize();
    if (fp) fprintf(fp, "hid_init=0x%x\n", init_rc);
    if (R_SUCCEEDED(init_rc)) {
        Service *srv = hidGetServiceSession();
        const u32 revisions[] = {0u, 1u, 2u, 3u, 0xFFFFu};
        for (size_t i = 0; i < sizeof(revisions) / sizeof(revisions[0]); ++i) {
            Result rc = dispatch_hid_cmd109(srv, 0ull, revisions[i]);
            if (fp) fprintf(fp, "cmd109 rev=%u rc=0x%x\n", revisions[i], rc);
        }
        // Check repeat activation lifecycle on rev=0 and exit cleanly.
        Result rc_rep = dispatch_hid_cmd109(srv, 0ull, 0u);
        if (fp) fprintf(fp, "cmd109_repeat rev=0 rc=0x%x\n", rc_rep);
        hidExit();
    }

    if (fp) {
        fprintf(fp, "PROBE_COMPLETE\n");
        fclose(fp);
    }
    return 0;
}
