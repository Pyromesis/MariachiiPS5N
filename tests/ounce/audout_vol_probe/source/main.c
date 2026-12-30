// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
//
// PENDING_REAL_SWITCH2_HW_ORACLE:
// Probes audout master-volume readback and two-session gain pulse behavior
// WITHOUT asserting unmeasured Switch 2 hardware ground truth.

#include <switch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void probe_vol(FILE *fp, const char *label) {
    float vol = -1.0f;
    Result grc = audoutGetAudioOutVolume(&vol);
    if (fp) fprintf(fp, "%s get_vol rc=0x%x val=%.4f\n", label, grc, (double)vol);
}

int main(void) {
    FILE *fp = fopen("sdmc:/audout_vol_probe.txt", "w");
    if (fp) fprintf(fp, "PENDING_REAL_SWITCH2_HW_ORACLE\n");
    svcOutputDebugString("audout_vol_probe: PENDING_REAL_SWITCH2_HW_ORACLE", 48);

    Result init_rc = audoutInitialize();
    if (fp) fprintf(fp, "audout_init=0x%x\n", init_rc);
    if (R_SUCCEEDED(init_rc)) {
        probe_vol(fp, "initial");
        const float test_vols[] = {0.5f, 0.25f, 1.0f, 0.0f, 1.0f};
        for (size_t i = 0; i < sizeof(test_vols) / sizeof(test_vols[0]); ++i) {
            Result src = audoutSetAudioOutVolume(test_vols[i]);
            float rb = -1.0f;
            Result grc = audoutGetAudioOutVolume(&rb);
            if (fp) fprintf(fp, "set=%.3f set_rc=0x%x get_rc=0x%x readback=%.4f\n",
                            (double)test_vols[i], src, grc, (double)rb);
        }

        // Open a second audout:u session to observe shared vs per-session volume semantics.
        Service srv_b;
        Result ob = smGetService(&srv_b, "audout:u");
        if (fp) fprintf(fp, "second_sm_open rc=0x%x\n", ob);
        if (R_SUCCEEDED(ob)) {
            Result sb_rc = audoutSetAudioOutVolume(0.75f);
            float rb_after = -1.0f;
            Result grc_after = audoutGetAudioOutVolume(&rb_after);
            if (fp) fprintf(fp, "after_s2_open set=0.750 set_rc=0x%x get_rc=0x%x rb=%.4f\n",
                            sb_rc, grc_after, (double)rb_after);
            serviceClose(&srv_b);
        }
        audoutExit();
    }

    if (fp) {
        fprintf(fp, "PROBE_COMPLETE\n");
        fclose(fp);
    }
    return 0;
}
