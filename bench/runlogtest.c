/* runlogtest -- does a run-log record survive several threads writing it?
 *
 * --instances gives every pipeline thread its own record clock
 * (runlog_thread_tag), so concurrent writers are the design. A record emitted
 * as prefix + body + newline is three stdio calls, and stdio locks per CALL,
 * so two threads can splice one record into another's. This hammers that
 * window and then checks every record is one whole line:
 *
 *   - a record line must START with the timestamp;
 *   - and must contain no SECOND timestamp, which is what a splice looks
 *     like.
 *
 * Exit 0 if every record is whole, 1 otherwise. No GPU, no job data, ~1 s.
 *
 *   make runlogcheck                             must PASS
 *   make runlogcheck DEFS=-DRUNLOG_SPLIT_WRITE   must FAIL  (the control:
 *                                                 the three-call form)
 *
 * The burst here is far more pressure than a band puts on this -- the default
 * record period is 300 s -- so the rate it reports is a demonstration of the
 * mechanism, not an estimate of how often a real run would splice one.
 *
 * HOW OFTEN THE CONTROL SPLICES DEPENDS ON THE MACHINE, and it has already
 * been observed not to splice at all. The window the race needs is the gap
 * BETWEEN two stdio calls -- nanoseconds -- so it is entered by a thread
 * genuinely running at the same instant on another core, not by timer
 * preemption. Measured: 20 cores, 4 threads -> 2,978 of 16,000 spliced; one
 * core, 4 threads -> 0, 0, 1, 0 over four runs. A cluster batch job reported
 * 0 of 16,000 and its control PASSED, which is the failure this note exists
 * to stop anyone repeating.
 *
 * SO THE CONTROL REFUSES TO SUCCEED EITHER WAY. Built with
 * -DRUNLOG_SPLIT_WRITE it exits non-zero whatever happens: 1 if it reproduced
 * the splice (the gate can discriminate here, which is what a control is for)
 * and 2 with an explicit message if it could not (this machine cannot
 * discriminate, so the gate is weak here -- information, not a pass). Only
 * the fixed build can exit 0.
 */
/* sched_getaffinity/CPU_COUNT are GNU extensions and the tree compiles this
 * with -std=c11, which hides them. Must precede every system header. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "runlog.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

#define NTHREAD 8
#define NREC    4000

static void *hammer(void *arg)
{
    const int k = *(const int *)arg;
    char tag[16];
    snprintf(tag, sizeof tag, "inst%d", k);
    runlog_thread_tag(tag);
    for (int i = 0; i < NREC; i++)
        runlog_record("q=%llu rho=%llu nq=%d thread=%d iteration=%d of a"
                      " record long enough to straddle the stdio buffer",
                      (unsigned long long)(1000003u * (unsigned)i),
                      (unsigned long long)(7u * (unsigned)i), i, k, i);
    return NULL;
}

/* How many cores this process can actually run on -- the AFFINITY mask, not
 * the online count. The two differ exactly when it matters: a run pinned to
 * one core of twenty cannot reproduce the splice, and reporting "20 cores"
 * there would point a reader at the wrong reason. */
static long usable_cpus(void)
{
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) return CPU_COUNT(&set);
#endif
    return sysconf(_SC_NPROCESSORS_ONLN);
}

/* A timestamp as runlog_stamp writes it: YYYY-MM-DDT */
static int is_stamp(const char *s)
{
    for (int i = 0; i < 4; i++) if (s[i] < '0' || s[i] > '9') return 0;
    if (s[4] != '-') return 0;
    for (int i = 5; i < 7; i++) if (s[i] < '0' || s[i] > '9') return 0;
    if (s[7] != '-') return 0;
    for (int i = 8; i < 10; i++) if (s[i] < '0' || s[i] > '9') return 0;
    return s[10] == 'T';
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/tmp/rlstress.log";
    pthread_t th[NTHREAD];
    int idx[NTHREAD];
    char line[8192];
    long records = 0, bad_start = 0, spliced = 0, lost;
    long ncpu = usable_cpus();
    int damaged;
    FILE *f;

    remove(path);
    if (runlog_open(path, 1e9)) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    for (int k = 0; k < NTHREAD; k++) { idx[k] = k; pthread_create(&th[k], NULL, hammer, &idx[k]); }
    for (int k = 0; k < NTHREAD; k++) pthread_join(th[k], NULL);
    runlog_close();

    if (!(f = fopen(path, "rb"))) { perror(path); return 2; }
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        records++;
        if (strlen(line) < 11 || !is_stamp(line)) { bad_start++; continue; }
        for (size_t i = 1; line[i] && line[i + 10]; i++)
            if (is_stamp(line + i)) { spliced++; break; }
    }
    fclose(f);
    /* A SHORT COUNT IS A FAILURE, not a note. Two spliced records are read
     * back as one line, so the damage can show up purely as records that are
     * no longer there -- and a run that lost a third of its records while
     * every surviving line happened to look well-formed would otherwise have
     * been reported as PASS. */
    lost = (long)NTHREAD * NREC - records;
    damaged = bad_start || spliced || lost;
    printf("%-6s records %ld   not starting with a timestamp %ld   spliced %ld"
           "   lost %ld   (%d threads on %ld core%s)\n",
           damaged ? "FAIL" : "PASS", records, bad_start, spliced, lost,
           NTHREAD, ncpu, ncpu == 1 ? "" : "s");
#ifdef RUNLOG_SPLIT_WRITE
    /* THE CONTROL CANNOT REPORT SUCCESS. Finding no damage here does not mean
     * the three-call form is safe -- it means this machine did not provide
     * the parallelism the race needs, so the gate proves nothing on it. Say
     * which of the two it is and exit non-zero for both. */
    if (!damaged)
        printf("       the splice did not reproduce on this machine (%ld "
               "core%s): runlogcheck CANNOT DISCRIMINATE here, and a\n"
               "       passing `make runlogcheck` on it is not evidence.\n",
               ncpu, ncpu == 1 ? "" : "s");
    return damaged ? 1 : 2;
#else
    return damaged ? 1 : 0;
#endif
}
