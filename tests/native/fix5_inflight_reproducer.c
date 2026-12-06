/*
 * Regression replacement for the original reproducer, which used to PASS by
 * demonstrating that a held generation-0 frame was relabeled generation 1.
 * It now executes the actual native ownership/accounting harness.  A PASS
 * means stale-generation frame metadata was rejected at mux, PGIE and tracker
 * accounting; see fix5_generation_harness.c for deterministic scenarios.
 */
#include "fix5_generation_harness.c"
