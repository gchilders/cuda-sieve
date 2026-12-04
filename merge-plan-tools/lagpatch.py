#!/usr/bin/env python3
"""Patch pipeline.cuh for the --target-rels lag diagnosis.

modes:
  trace     merged tree + a timeline of every flush start / join, plus counters
  fix       hoist the opportunistic --cof-async join out of the host-only
            enqueue branch so the speculative (--q-pipeline) branch reaches it
  fixtrace  both

EVERY replace is asserted.  An unasserted src.replace is a silent no-op, which
is the failure this tree records more often than any other.
"""
import sys

path, mode = sys.argv[1], sys.argv[2]
assert mode in ("trace", "fix", "fixtrace"), mode
src = open(path).read()
trace = mode in ("trace", "fixtrace")
fix   = mode in ("fix", "fixtrace")

def rep(old, new, n=1):
    global src
    assert src.count(old) == n, "anchor x%d (found %d): %r" % (n, src.count(old), old[:90])
    src = src.replace(old, new)

# ---- A1: file-scope diagnostics, declared before cofa_wait uses them --------
if trace:
    rep("static int cofa_wait(cofasync_t *A, cofq_t *Q)\n",
        "static unsigned long long g_lag_nq = 0, g_lag_opp = 0,\n"
        "                          g_lag_spec = 0, g_lag_host = 0;\n"
        "static int g_lag_site = 0;   /* 1 = flush-site wait, 2 = opportunistic */\n"
        "\n"
        "static int cofa_wait(cofasync_t *A, cofq_t *Q)\n")

    # ---- A2: every join, with the site that reached it ---------------------
    rep("    Q->valve_parked = A->F.valve_parked;\n",
        "    Q->valve_parked = A->F.valve_parked;\n"
        "    fprintf(stderr, \"[lag] join   site=%d nq=%llu Q.nrel=%llu Q.n=%u\\n\",\n"
        "            g_lag_site, g_lag_nq, (unsigned long long)Q->nrel,\n"
        "            (unsigned)Q->n);\n")

    # ---- A3: every hand-over ----------------------------------------------
    rep("    A->nflush++;\n",
        "    A->nflush++;\n"
        "    fprintf(stderr, \"[lag] start  nflush=%d nq=%llu handed=%u\\n\",\n"
        "            A->nflush, g_lag_nq, (unsigned)A->F.n);\n")

    # ---- A4: the q the diagnostics are read against ------------------------
    rep("        wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,\n"
        "             (unsigned long long)nqdone);\n",
        "        wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,\n"
        "             (unsigned long long)nqdone);\n"
        "        g_lag_nq = nqdone;\n")

    # ---- A5: which enqueue path each slab took -----------------------------
    rep("#if COFQ_TEST_HASH\n"
        "            if (cfg->cofactor && nacc_s) (spec_enq ? tb_qh_spec : tb_qh_host)++;\n"
        "#endif\n",
        "#if COFQ_TEST_HASH\n"
        "            if (cfg->cofactor && nacc_s) (spec_enq ? tb_qh_spec : tb_qh_host)++;\n"
        "#endif\n"
        "            if (cfg->cofactor && nacc_s) (spec_enq ? g_lag_spec : g_lag_host)++;\n")

    # ---- A6: tag the serialising wait at the flush site --------------------
    rep("                        if (cofa_wait(&A, &Q)) { rc = -1; break; }\n"
        "                        if (want_ck()) {\n",
        "                        g_lag_site = 1;\n"
        "                        if (cofa_wait(&A, &Q)) { rc = -1; break; }\n"
        "                        if (want_ck()) {\n")

    # ---- A9: the inline (non --cof-async) flush, for the control arm -------
    rep("                    } else {\n"
        "                        if (cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0,\n",
        "                    } else {\n"
        "                        fprintf(stderr, \"[lag] inline nq=%llu Q.n=%u\\n\",\n"
        "                                g_lag_nq, (unsigned)Q.n);\n"
        "                        if (cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0,\n")

    # ---- A8: the totals ----------------------------------------------------
    rep("#if COFQ_TEST_HASH\n"
        "    fprintf(stderr, \"  tb_qh: %llu slab(s) enqueued in TD, %llu after\\n\",\n"
        "            tb_qh_spec, tb_qh_host);\n"
        "#endif\n",
        "#if COFQ_TEST_HASH\n"
        "    fprintf(stderr, \"  tb_qh: %llu slab(s) enqueued in TD, %llu after\\n\",\n"
        "            tb_qh_spec, tb_qh_host);\n"
        "#endif\n"
        "    fprintf(stderr, \"[lag] TOTALS spec=%llu host=%llu oppjoin=%llu\\n\",\n"
        "            g_lag_spec, g_lag_host, g_lag_opp);\n")

# ---- A7: the opportunistic join itself -------------------------------------
OPP = ("                Q.n += nacc_s;\n"
       "                /* --cof-async: a flush that has finished (and checkpointed\n"
       "                 * itself) is joined HERE rather than at the next queue-full,\n"
       "                 * so --target-rels and the progress line see its relations a\n"
       "                 * whole flush interval sooner. The join cannot wait: the\n"
       "                 * thread has already returned. */\n"
       "                if (A.busy && A.fin->load(std::memory_order_acquire))\n"
       "                    if (cofa_wait(&A, &Q)) { rc = -1; break; }\n"
       "            }\n")

tag = ("                g_lag_site = 2; g_lag_opp++;\n" if trace else "")
COM = ("            /* --cof-async: a flush that has finished (and checkpointed\n"
       "             * itself) is joined HERE rather than at the next queue-full,\n"
       "             * so --target-rels and the progress line see its relations a\n"
       "             * whole flush interval sooner. The join cannot wait: the\n"
       "             * thread has already returned. */\n")

if fix:
    rep(OPP,
        "                Q.n += nacc_s;\n"
        "            }\n"
        + COM
        + ("            " + tag.strip() + "\n" if trace else "")
        + "            if (cfg->cofactor && A.busy &&\n"
          "                A.fin->load(std::memory_order_acquire))\n"
          "                if (cofa_wait(&A, &Q)) { rc = -1; break; }\n")
elif trace:
    rep(OPP,
        "                Q.n += nacc_s;\n"
        + COM.replace("\n            ", "\n                ").replace("            /*", "                /*")
        + tag
        + "                if (A.busy && A.fin->load(std::memory_order_acquire))\n"
          "                    if (cofa_wait(&A, &Q)) { rc = -1; break; }\n"
          "            }\n")

open(path, "w").write(src)
print("patched %s mode=%s" % (path, mode))
