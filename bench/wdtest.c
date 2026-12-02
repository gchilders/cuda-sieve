/* wdtest.c -- the watchdog's per-thread heartbeat slots, exercised.
 *
 * WHY THIS EXISTS. The slots are the half of the watchdog that `--instances`
 * needs and that nothing else calls: on a single-pipeline run slot 0 is the
 * only one ever used, so every ordinary gate in this tree walks straight past
 * wd_bind/wd_active and the per-slot loop in wd_loop. Code nothing runs is not
 * code that works, and the failure the slots exist to prevent -- one busy
 * pipeline masking another's stall -- is silent: the watchdog simply says
 * nothing, which is also what a healthy run looks like.
 *
 * So this drives the watchdog directly, with threads that stall on purpose,
 * and reads back the report file. It needs no GPU and no job data; the GPU
 * columns read "n/a" because nothing has bound NVML, which is fine -- what is
 * under test is WHICH slot reports and WHEN, not what the report says about
 * the card.
 *
 * ONE CASE PER PROCESS, deliberately. W, WS and wd_multi are statics with no
 * reset, and `wd_multi` in particular is sticky by design (once a second slot
 * has been used, every later report is labelled). A second case in the same
 * process would inherit it and case `solo` would pass for the wrong reason.
 *
 * THE CONTROL IS `make wdcheck DEFS=-DWD_SLOTS=1`: every bind then clamps to
 * slot 0, which is exactly the single-counter watchdog these slots replace,
 * and case `mask` must FAIL. It is the only case the control discriminates,
 * and that is the right one -- masking is the whole claim. */
/* pthreads and nanosleep under -std=c11, the same declaration watchdog.c
 * needs and for the same reason. `usleep` would do as well and is NOT used:
 * it is the one of the two that -std=c11 leaves undeclared even with this
 * macro set, which cost a gate run to find out. */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "watchdog.h"

#define WDT_STALL_S   1.0
#define WDT_RUN_MS    3000
#define WDT_TICK_MS   50

static const char *LOG = "wdtest.log";

static void nap_ms(int ms)
{
    struct timespec ts;
    ts.tv_sec  = ms / 1000;
    ts.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}

/* A thread that keeps its slot's counter moving for the whole case. */
static void *busy(void *arg)
{
    const int slot = *(const int *)arg;
    if (slot >= 0) wd_bind(slot); else wd_bind(-1);
    for (int t = 0; t < WDT_RUN_MS; t += WDT_TICK_MS) {
        wd_phase(slot >= 0 ? "busy.working" : "helper.waiting");
        nap_ms(WDT_TICK_MS);
    }
    return NULL;
}

/* A thread that names a phase and then stops making progress. */
static void *stuck(void *arg)
{
    wd_bind(*(const int *)arg);
    wd_phase("the.stuck.phase");
    wd_q(42, 7, 3);
    wd_slab(1, 4);
    nap_ms(WDT_RUN_MS);
    return NULL;
}

/* A thread that binds a slot and then declares itself idle on purpose. */
static void *idle(void *arg)
{
    wd_bind(*(const int *)arg);
    wd_phase("the.idle.phase");
    wd_active(0);
    nap_ms(WDT_RUN_MS);
    return NULL;
}

static char *slurp(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    char *buf;
    long n;
    *len_out = 0;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    buf[n] = 0; *len_out = (size_t)n;
    fclose(f);
    return buf;
}

static int nfail = 0;

static void want(int ok, const char *what)
{
    printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) nfail++;
}

static void want_has(const char *hay, const char *needle, int present,
                     const char *what)
{
    const int got = hay && strstr(hay, needle) != NULL;
    want(got == present, what);
}

int main(int argc, char **argv)
{
    const char *which = argc > 1 ? argv[1] : "";
    pthread_t a, b;
    int s1 = 1, s2 = 2, helper = -1;
    char *log;
    size_t n;

    remove(LOG);
    if (wd_start(WDT_STALL_S, 0.0, LOG) != 0) {
        fprintf(stderr, "wdtest: the watchdog thread did not start\n");
        return 1;
    }

    if (!strcmp(which, "solo")) {
        /* No binds anywhere: slot 0, the way every single-pipeline run uses
         * it. The report must look exactly as it did before slots existed. */
        printf("wdtest solo: one thread, slot 0, no binds\n");
        wd_phase("the.stuck.phase");
        nap_ms(WDT_RUN_MS);
    }
    else if (!strcmp(which, "mask")) {
        /* THE CASE THE SLOTS EXIST FOR. One instance keeps working while
         * another wedges; a single shared counter reports neither. */
        printf("wdtest mask: slot 1 busy, slot 2 stalled\n");
        wd_active(0);                       /* main: parked in the join */
        pthread_create(&a, NULL, busy, &s1);
        pthread_create(&b, NULL, stuck, &s2);
        pthread_join(a, NULL); pthread_join(b, NULL);
    }
    else if (!strcmp(which, "idle")) {
        /* Inactive is not stalled: a finished instance must not report. */
        printf("wdtest idle: slot 1 bound, then wd_active(0)\n");
        wd_active(0);
        pthread_create(&a, NULL, idle, &s1);
        pthread_join(a, NULL);
    }
    else if (!strcmp(which, "helper")) {
        /* wd_bind(-1): a helper thread's heartbeats must neither relabel the
         * sieve slot's phase nor count as progress for it. */
        printf("wdtest helper: slot 1 stalled, a wd_bind(-1) helper spinning\n");
        wd_active(0);
        pthread_create(&a, NULL, busy, &helper);
        pthread_create(&b, NULL, stuck, &s1);
        pthread_join(a, NULL); pthread_join(b, NULL);
    }
    else {
        fprintf(stderr, "usage: wdtest solo|mask|idle|helper\n");
        return 2;
    }

    wd_stop();
    log = slurp(LOG, &n);

    if (!strcmp(which, "solo")) {
        want(log != NULL && n > 0, "a stall on slot 0 is reported");
        want_has(log, "the.stuck.phase", 1, "the report names the phase");
        want_has(log, "instance", 0, "no instance label on a one-slot run");
        want_has(log, "main thread", 0, "no main-thread label either");
    }
    else if (!strcmp(which, "mask")) {
        want(log != NULL && n > 0,
             "the stalled slot is reported THROUGH the busy one");
        want_has(log, "the.stuck.phase", 1, "the report names the stalled phase");
        want_has(log, "instance 1", 1, "and names slot 2 as instance 1");
        want_has(log, "busy.working", 0, "the busy slot never reports");
    }
    else if (!strcmp(which, "idle")) {
        want(log == NULL || n == 0, "an inactive slot does not report");
    }
    else {
        want(log != NULL && n > 0,
             "a helper's heartbeats do not mask the slot it serves");
        want_has(log, "the.stuck.phase", 1, "the report names the SIEVE phase");
        want_has(log, "helper.waiting", 0, "and never the helper's");
    }

    free(log);
    remove(LOG);
    printf("wdtest %s: %s\n", which, nfail ? "FAILED" : "passed");
    return nfail ? 1 : 0;
}
