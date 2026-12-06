#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "six_live_monitor.c"

typedef struct {
  NvDsBatchMeta batch;
  NvDsFrameMeta frames[6];
  NvDsUserMeta users[6][2];
  NvDsMetaList frame_nodes[6];
  NvDsMetaList user_nodes[6][2];
  guint frame_count;
  GstBuffer *buffer;
} Fixture;

typedef struct {
  GMutex lock;
  GCond condition;
  gboolean released;
  gboolean finished;
  Fixture *fixture;
  guint stage;
} DeferredFrame;

typedef struct {
  GMutex lock;
  GCond condition;
  gboolean start;
  guint ready;
  guint finished;
} RaceGate;

typedef struct {
  RaceGate *gate;
  Fixture *fixture;
  guint stage;
} RaceFrameWork;

static gint synthetic_pts = 1000;

static void setup_monitor(void) {
  gchar owner_name[] = SOURCE_OWNER_META_NAME;
  gst_init(NULL, NULL);
  g_mutex_init(&monitor_lock);
  g_mutex_init(&telemetry_lock);
  enabled = TRUE;
  telemetry_enabled = TRUE;
  g_atomic_int_set(&ownership_stopping, 0);
  source_owner_meta_type = nvds_get_user_meta_type(owner_name);
  assert(source_owner_meta_type >= NVDS_START_USER_META);
  for (guint i = 0; i < 6; ++i) {
    source_generation[i] = 0;
    source_output_sequence[i] = 0;
    source_epoch_ready[i] = TRUE;
    source_lifecycle[i].state = "online";
    source_lifecycle[i].generation = 0;
    source_lifecycle[i].revision = 1;
  }
}

static gboolean find_owner_gst_meta(GstBuffer *buffer, SourceOwnerToken *out) {
  gpointer iter = NULL;
  GstMeta *gst_meta;
  while ((gst_meta = gst_buffer_iterate_meta(buffer, &iter))) {
    if (gst_meta->info->api != NVDS_META_API_TYPE)
      continue;
    NvDsMeta *meta = (NvDsMeta *)gst_meta;
    if (meta->meta_type == source_owner_meta_type && meta->meta_data) {
      memcpy(out, meta->meta_data, sizeof *out);
      return TRUE;
    }
  }
  return FALSE;
}

static gboolean try_stamp_source_buffer(guint source_id,
    SourceOwnerToken *result) {
  GstBuffer *input = gst_buffer_new();
  assert(input);
  GST_BUFFER_PTS(input) = (GstClockTime)g_atomic_int_add(&synthetic_pts, 1);
  GstPadProbeInfo info = {0};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = input;
  assert(source_lineage_probe(NULL, &info,
      GUINT_TO_POINTER(source_id)) == GST_PAD_PROBE_OK);
  GstBuffer *stamped = GST_PAD_PROBE_INFO_BUFFER(&info);
  gboolean found = stamped && find_owner_gst_meta(stamped, result);
  gst_buffer_unref(stamped);
  return found;
}

static SourceOwnerToken stamp_source_buffer(guint source_id) {
  SourceOwnerToken result = {0};
  if (!try_stamp_source_buffer(source_id, &result)) {
    fprintf(stderr, "lineage stamp missing: source=%u meta_type=%d enabled=%d epoch=%d state=%s attach_failures=%d\n",
        source_id, source_owner_meta_type, enabled, source_epoch_ready[source_id],
        source_lifecycle[source_id].state,
        g_atomic_int_get(&source_owner_attach_failures[source_id]));
    abort();
  }
  return result;
}

static void gst_meta_copy_and_probe_writability_test(guint source_id) {
  GstBuffer *shared = gst_buffer_new();
  assert(shared);
  GstBuffer *other_owner = gst_buffer_ref(shared);
  GST_BUFFER_PTS(shared) = 77;
  GstPadProbeInfo info = {0};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = shared;
  assert(source_lineage_probe(NULL, &info,
      GUINT_TO_POINTER(source_id)) == GST_PAD_PROBE_OK);
  GstBuffer *writable = GST_PAD_PROBE_INFO_BUFFER(&info);
  SourceOwnerToken token = {0};
  assert(writable && writable != other_owner);
  assert(find_owner_gst_meta(writable, &token));
  assert(!buffer_has_source_owner_meta(other_owner));

  GstBuffer *copy = gst_buffer_copy(writable);
  SourceOwnerToken copied = {0};
  assert(copy && find_owner_gst_meta(copy, &copied));
  assert(copied.source_id == token.source_id &&
      copied.generation == token.generation &&
      copied.source_sequence == token.source_sequence &&
      copied.source_pts == token.source_pts);
  gst_buffer_unref(copy);
  gst_buffer_unref(writable);
  gst_buffer_unref(other_owner);
}

static void simulate_decoded_output(guint source_id) {
  GstPad *pad = gst_pad_new("synthetic-decoder-src", GST_PAD_SRC);
  assert(pad);
  gst_pad_set_active(pad, TRUE);
  GstCaps *caps = gst_caps_new_simple("video/x-raw", "width", G_TYPE_INT,
      640, "height", G_TYPE_INT, 360, NULL);
  GstCapsFeatures *features = gst_caps_features_new("memory:NVMM", NULL);
  gst_caps_set_features(caps, 0, features);
  assert(gst_pad_set_caps(pad, caps));
  gst_caps_unref(caps);
  GstBuffer *buffer = gst_buffer_new();
  GST_BUFFER_PTS(buffer) = 8000 + source_output_sequence[source_id];
  GstPadProbeInfo info = {0};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = buffer;
  decode_probe(pad, &info, GUINT_TO_POINTER(source_id));
  gst_buffer_unref(GST_PAD_PROBE_INFO_BUFFER(&info));
  gst_pad_set_active(pad, FALSE);
  gst_object_unref(pad);
}

static void fixture_init(Fixture *fixture, const SourceOwnerToken *tokens[],
    const gboolean present[], const guint counts[], guint n) {
  memset(fixture, 0, sizeof *fixture);
  fixture->frame_count = n;
  fixture->buffer = gst_buffer_new();
  assert(fixture->buffer);
  GST_BUFFER_PTS(fixture->buffer) = 5000;
  NvDsMeta *batch_meta = gst_buffer_add_nvds_meta(fixture->buffer,
      &fixture->batch, NULL, NULL, NULL);
  assert(batch_meta);
  batch_meta->meta_type = NVDS_BATCH_GST_META;
  NvDsMetaList *previous_frame = NULL;
  for (guint i = 0; i < n; ++i) {
    NvDsFrameMeta *frame = &fixture->frames[i];
    frame->source_id = tokens[i] ? tokens[i]->source_id : i;
    frame->pad_index = frame->source_id;
    frame->frame_num = 100 + i;
    /* Match the exact source-buffer PTS carried by this immutable owner
     * token. A shared batch buffer PTS is not a source-frame identity. */
    frame->buf_pts = tokens[i] ? tokens[i]->source_pts :
        GST_BUFFER_PTS(fixture->buffer);
    frame->source_frame_width = 640;
    frame->source_frame_height = 360;
    frame->pipeline_width = 640;
    frame->pipeline_height = 360;
    fixture->frame_nodes[i].data = frame;
    if (previous_frame)
      previous_frame->next = &fixture->frame_nodes[i];
    else
      fixture->batch.frame_meta_list = &fixture->frame_nodes[i];
    previous_frame = &fixture->frame_nodes[i];

    guint user_count = counts ? counts[i] : (present && present[i] ? 1 : 0);
    NvDsMetaList *previous_user = NULL;
    for (guint j = 0; j < user_count && j < 2; ++j) {
      NvDsUserMeta gst_side_user_meta = {0};
      gst_side_user_meta.user_meta_data = (gpointer)tokens[i];
      fixture->users[i][j].user_meta_data =
          source_owner_to_frame_meta(&gst_side_user_meta, NULL);
      fixture->users[i][j].base_meta.meta_type = source_owner_meta_type;
      fixture->user_nodes[i][j].data = &fixture->users[i][j];
      if (previous_user)
        previous_user->next = &fixture->user_nodes[i][j];
      else
        frame->frame_user_meta_list = &fixture->user_nodes[i][j];
      previous_user = &fixture->user_nodes[i][j];
    }
  }
}

static void fixture_process(Fixture *fixture, guint stage) {
  GstPadProbeInfo info = {0};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = fixture->buffer;
  metadata_probe(NULL, &info, GUINT_TO_POINTER(stage));
}

static void fixture_clear(Fixture *fixture) {
  for (guint i = 0; i < fixture->frame_count; ++i)
    for (guint j = 0; j < 2; ++j)
      source_owner_frame_meta_release(&fixture->users[i][j], NULL);
  if (fixture->buffer)
    gst_buffer_unref(fixture->buffer);
}

static void assert_rejected_all_stages(const SourceOwnerToken *token,
    guint source_id) {
  guint64 before[4];
  for (guint stage = 1; stage <= 3; ++stage)
    before[stage] = stages[stage][source_id].count;
  const SourceOwnerToken *tokens[] = {token};
  const gboolean present[] = {TRUE};
  Fixture fixture;
  fixture_init(&fixture, tokens, present, NULL, 1);
  fixture_process(&fixture, 1);
  fixture_process(&fixture, 2);
  fixture_process(&fixture, 3);
  fixture_clear(&fixture);
  for (guint stage = 1; stage <= 3; ++stage)
    assert(stages[stage][source_id].count == before[stage]);
}

static gpointer deferred_frame_thread(gpointer data) {
  DeferredFrame *deferred = data;
  g_mutex_lock(&deferred->lock);
  while (!deferred->released)
    g_cond_wait(&deferred->condition, &deferred->lock);
  g_mutex_unlock(&deferred->lock);
  fixture_process(deferred->fixture, deferred->stage);
  g_mutex_lock(&deferred->lock);
  deferred->finished = TRUE;
  g_cond_broadcast(&deferred->condition);
  g_mutex_unlock(&deferred->lock);
  return NULL;
}

static void race_gate_wait(RaceGate *gate) {
  g_mutex_lock(&gate->lock);
  gate->ready++;
  g_cond_broadcast(&gate->condition);
  while (!gate->start)
    g_cond_wait(&gate->condition, &gate->lock);
  g_mutex_unlock(&gate->lock);
}

static void race_gate_done(RaceGate *gate) {
  g_mutex_lock(&gate->lock);
  gate->finished++;
  g_cond_broadcast(&gate->condition);
  g_mutex_unlock(&gate->lock);
}

static gpointer reconnect_racer(gpointer data) {
  RaceGate *gate = data;
  race_gate_wait(gate);
  for (guint i = 0; i < 32; ++i) {
    six_live_source_reconnecting(4);
    six_live_source_generation_boundary(4);
    simulate_decoded_output(4); /* Reopen only on a fresh decoded buffer. */
  }
  race_gate_done(gate);
  return NULL;
}

static gpointer lineage_racer(gpointer data) {
  RaceGate *gate = data;
  race_gate_wait(gate);
  for (guint i = 0; i < 512; ++i) {
    SourceOwnerToken token = {0};
    if (!try_stamp_source_buffer(4, &token))
      continue; /* Reconnect quarantine or lock contention fails closed. */
    const SourceOwnerToken *tokens[] = {&token};
    const gboolean present[] = {TRUE};
    Fixture fixture;
    fixture_init(&fixture, tokens, present, NULL, 1);
    fixture_process(&fixture, 3);
    fixture_clear(&fixture);
  }
  race_gate_done(gate);
  return NULL;
}

static gpointer shutdown_racer(gpointer data) {
  RaceGate *gate = data;
  race_gate_wait(gate);
  six_live_stop();
  race_gate_done(gate);
  return NULL;
}

static gpointer repeated_frame_racer(gpointer data) {
  RaceFrameWork *work = data;
  race_gate_wait(work->gate);
  for (guint i = 0; i < 512; ++i)
    fixture_process(work->fixture, work->stage);
  race_gate_done(work->gate);
  return NULL;
}

static void deterministic_late_frame_test(guint source_id) {
  SourceOwnerToken old = stamp_source_buffer(source_id);
  const SourceOwnerToken *tokens[] = {&old};
  const gboolean present[] = {TRUE};
  Fixture fixture;
  fixture_init(&fixture, tokens, present, NULL, 1);
  DeferredFrame deferred = {0};
  g_mutex_init(&deferred.lock);
  g_cond_init(&deferred.condition);
  deferred.fixture = &fixture;
  deferred.stage = 3;
  GThread *thread = g_thread_new("held-old-frame", deferred_frame_thread,
      &deferred);
  /* The worker has not been released: establish and commit the boundary first. */
  six_live_source_reconnecting(source_id);
  guint64 decoded_before = stages[0][source_id].count;
  simulate_decoded_output(source_id); /* Quarantined decode cannot count. */
  assert(stages[0][source_id].count == decoded_before);
  six_live_source_generation_boundary(source_id);
  simulate_decoded_output(source_id); /* First fresh decode opens the epoch. */
  guint64 before = stages[3][source_id].count;
  g_mutex_lock(&deferred.lock);
  deferred.released = TRUE;
  g_cond_broadcast(&deferred.condition);
  gint64 deadline = g_get_monotonic_time() + 2 * G_TIME_SPAN_SECOND;
  while (!deferred.finished && g_cond_wait_until(&deferred.condition,
          &deferred.lock, deadline)) {}
  gboolean finished = deferred.finished;
  g_mutex_unlock(&deferred.lock);
  assert(finished);
  g_thread_join(thread);
  assert(stages[3][source_id].count == before);
  fixture_clear(&fixture);
  g_cond_clear(&deferred.condition);
  g_mutex_clear(&deferred.lock);
}

static void lineage_lock_contention_fails_closed(guint source_id) {
  GstBuffer *buffer = gst_buffer_new();
  GstPadProbeInfo info = {0};
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = buffer;
  gint before = g_atomic_int_get(&source_owner_attach_failures[source_id]);
  g_mutex_lock(&monitor_lock);
  source_lineage_probe(NULL, &info, GUINT_TO_POINTER(source_id));
  g_mutex_unlock(&monitor_lock);
  assert(!find_owner_gst_meta(GST_PAD_PROBE_INFO_BUFFER(&info),
      &(SourceOwnerToken){0}));
  assert(g_atomic_int_get(&source_owner_attach_failures[source_id]) == before + 1);
  gst_buffer_unref(GST_PAD_PROBE_INFO_BUFFER(&info));
}

static void concurrent_reconnect_and_lineage_test(void) {
  guint64 initial_generation = source_generation[4];
  RaceGate gate = {0};
  g_mutex_init(&gate.lock);
  g_cond_init(&gate.condition);
  GThread *reconnect = g_thread_new("reconnect-racer", reconnect_racer, &gate);
  GThread *lineage = g_thread_new("lineage-racer", lineage_racer, &gate);
  g_mutex_lock(&gate.lock);
  gint64 deadline = g_get_monotonic_time() + 2 * G_TIME_SPAN_SECOND;
  while (gate.ready != 2 && g_cond_wait_until(&gate.condition, &gate.lock,
          deadline)) {}
  assert(gate.ready == 2);
  gate.start = TRUE;
  g_cond_broadcast(&gate.condition);
  deadline = g_get_monotonic_time() + 3 * G_TIME_SPAN_SECOND;
  while (gate.finished != 2 && g_cond_wait_until(&gate.condition, &gate.lock,
          deadline)) {}
  assert(gate.finished == 2);
  g_mutex_unlock(&gate.lock);
  g_thread_join(reconnect);
  g_thread_join(lineage);
  assert(source_generation[4] == initial_generation + 32);
  if (tracker_snapshots[4].valid)
    assert(tracker_snapshots[4].source_generation == source_generation[4]);
  g_cond_clear(&gate.condition);
  g_mutex_clear(&gate.lock);
}

static void concurrent_shutdown_and_frames_test(void) {
  SourceOwnerToken token = stamp_source_buffer(5);
  const SourceOwnerToken *tokens[] = {&token};
  const gboolean present[] = {TRUE};
  Fixture fixture;
  fixture_init(&fixture, tokens, present, NULL, 1);
  RaceGate gate = {0};
  g_mutex_init(&gate.lock);
  g_cond_init(&gate.condition);
  RaceFrameWork work = {.gate = &gate, .fixture = &fixture, .stage = 3};
  GThread *frames = g_thread_new("shutdown-frame-racer",
      repeated_frame_racer, &work);
  GThread *shutdown = g_thread_new("shutdown-racer", shutdown_racer, &gate);
  g_mutex_lock(&gate.lock);
  gint64 deadline = g_get_monotonic_time() + 2 * G_TIME_SPAN_SECOND;
  while (gate.ready != 2 && g_cond_wait_until(&gate.condition, &gate.lock,
          deadline)) {}
  assert(gate.ready == 2);
  gate.start = TRUE;
  g_cond_broadcast(&gate.condition);
  deadline = g_get_monotonic_time() + 3 * G_TIME_SPAN_SECOND;
  while (gate.finished != 2 && g_cond_wait_until(&gate.condition, &gate.lock,
          deadline)) {}
  assert(gate.finished == 2);
  g_mutex_unlock(&gate.lock);
  g_thread_join(frames);
  g_thread_join(shutdown);
  assert(g_atomic_int_get(&ownership_stopping));
  guint64 after_stop = stages[3][5].count;
  fixture_process(&fixture, 3);
  assert(stages[3][5].count == after_stop);
  fixture_clear(&fixture);
  g_cond_clear(&gate.condition);
  g_mutex_clear(&gate.lock);
}

static void process_owned_token(const SourceOwnerToken *token,
    Fixture *fixture) {
  const SourceOwnerToken *tokens[] = {token};
  const gboolean present[] = {TRUE};
  fixture_init(fixture, tokens, present, NULL, 1);
  fixture_process(fixture, 1);
  fixture_process(fixture, 2);
  fixture_process(fixture, 3);
}

static void assert_preview_owner(Fixture *fixture, gboolean expected,
    guint64 expected_generation) {
  guint64 generation = G_MAXUINT64;
  gboolean valid = six_live_preview_frame_generation(&fixture->frames[0],
      &generation);
  assert(valid == expected);
  if (expected)
    assert(generation == expected_generation);
}

static void exercise_generations_for_source(guint source_id) {
  simulate_decoded_output(source_id);
  SourceOwnerToken g0 = stamp_source_buffer(source_id);
  assert(g0.generation == 0 && g0.source_id == source_id);
  Fixture frame0;
  process_owned_token(&g0, &frame0);
  assert_preview_owner(&frame0, TRUE, 0);
  GstClockTime exact_pts = frame0.frames[0].buf_pts;
  frame0.frames[0].buf_pts = exact_pts + 1;
  assert_preview_owner(&frame0, FALSE, 0);
  frame0.frames[0].buf_pts = exact_pts;
  assert_preview_owner(&frame0, TRUE, 0);
  assert(tracker_snapshots[source_id].source_generation == 0);

  six_live_source_reconnecting(source_id);
  guint64 decoded_before = stages[0][source_id].count;
  simulate_decoded_output(source_id);
  assert(stages[0][source_id].count == decoded_before);
  six_live_source_generation_boundary(source_id);
  simulate_decoded_output(source_id);
  assert(source_generation[source_id] == 1 && source_epoch_ready[source_id]);
  assert_rejected_all_stages(&g0, source_id);
  /* Identical frame_num and PTS are deliberate: ownership comes from the
   * immutable frame token, not from those collision-prone lookup keys. */
  assert_preview_owner(&frame0, FALSE, 0);

  SourceOwnerToken g1 = stamp_source_buffer(source_id);
  assert(g1.generation == 1 && g1.source_sequence > g0.source_sequence);
  Fixture frame1;
  process_owned_token(&g1, &frame1);
  assert_preview_owner(&frame1, TRUE, 1);
  assert(tracker_snapshots[source_id].source_generation == 1);

  six_live_source_reconnecting(source_id);
  six_live_source_generation_boundary(source_id);
  simulate_decoded_output(source_id);
  assert(source_generation[source_id] == 2);
  assert_rejected_all_stages(&g1, source_id);
  assert_preview_owner(&frame1, FALSE, 1);

  SourceOwnerToken g2 = stamp_source_buffer(source_id);
  assert(g2.generation == 2 && g2.source_sequence > g1.source_sequence);
  Fixture frame2;
  process_owned_token(&g2, &frame2);
  assert_preview_owner(&frame2, TRUE, 2);
  assert(tracker_snapshots[source_id].source_generation == 2);

  fixture_clear(&frame0);
  fixture_clear(&frame1);
  fixture_clear(&frame2);
}

int main(void) {
  setup_monitor();
  lineage_lock_contention_fails_closed(5);
  gst_meta_copy_and_probe_writability_test(5);

  /* Every logical source independently crosses 0→1→2. Frame numbers and
   * timestamps deliberately repeat after reconnect to exercise preview-token
   * validation rather than key-based generation lookup. */
  for (guint source_id = 0; source_id < 6; ++source_id)
    exercise_generations_for_source(source_id);

  /* Unknown, malformed, duplicate and wrong-source owners fail closed. */
  const SourceOwnerToken *none[] = {NULL};
  const gboolean absent[] = {FALSE};
  Fixture missing;
  guint64 missing_before = stages[3][0].count;
  fixture_init(&missing, none, absent, NULL, 1);
  fixture_process(&missing, 3);
  fixture_clear(&missing);
  assert(stages[3][0].count == missing_before &&
      g_atomic_int_get(&source_owner_missing[0]) > 0);

  SourceOwnerToken current0 = stamp_source_buffer(0);
  SourceOwnerToken malformed = current0;
  malformed.magic = 0;
  const SourceOwnerToken *malformed_list[] = {&malformed};
  const gboolean present_bad[] = {TRUE};
  Fixture bad;
  fixture_init(&bad, malformed_list, present_bad, NULL, 1);
  fixture_process(&bad, 3);
  fixture_clear(&bad);
  assert(stages[3][0].count == missing_before);

  const SourceOwnerToken *duplicate_list[] = {&current0};
  const guint duplicate_counts[] = {2};
  Fixture duplicate;
  fixture_init(&duplicate, duplicate_list, NULL, duplicate_counts, 1);
  fixture_process(&duplicate, 3);
  fixture_clear(&duplicate);
  assert(stages[3][0].count == missing_before);

  SourceOwnerToken wrong = current0;
  wrong.source_id = 1;
  const SourceOwnerToken *wrong_list[] = {&wrong};
  const gboolean present_wrong[] = {TRUE};
  Fixture wrong_source;
  fixture_init(&wrong_source, wrong_list, present_wrong, NULL, 1);
  /* Fixture uses token's source_id; make frame source 0 to test mismatch. */
  wrong_source.frames[0].source_id = 0;
  wrong_source.frames[0].pad_index = 0;
  fixture_process(&wrong_source, 3);
  fixture_clear(&wrong_source);
  assert(stages[3][0].count == missing_before);
  assert(g_atomic_int_get(&source_owner_rejected[0]) >= 3);

  /* Mixed-source batch: reconnecting source 0 does not contaminate cameras 1–5. */
  SourceOwnerToken mixed_tokens[6];
  const SourceOwnerToken *mixed_ptrs[6];
  const gboolean mixed_present[6] = {TRUE, TRUE, TRUE, TRUE, TRUE, TRUE};
  for (guint i = 0; i < 6; ++i) {
    mixed_tokens[i] = stamp_source_buffer(i);
    mixed_ptrs[i] = &mixed_tokens[i];
  }
  Fixture mixed;
  fixture_init(&mixed, mixed_ptrs, mixed_present, NULL, 6);
  fixture_process(&mixed, 1);
  fixture_clear(&mixed);
  six_live_source_reconnecting(0);
  six_live_source_generation_boundary(0);
  simulate_decoded_output(0);
  guint64 unaffected[5];
  for (guint i = 1; i < 6; ++i)
    unaffected[i - 1] = stages[1][i].count;
  Fixture mixed_late;
  fixture_init(&mixed_late, mixed_ptrs, mixed_present, NULL, 6);
  fixture_process(&mixed_late, 1);
  fixture_clear(&mixed_late);
  assert(stages[1][0].count == 0);
  for (guint i = 1; i < 6; ++i)
    assert(stages[1][i].count == unaffected[i - 1] + 1);

  /* Deterministic in-flight late-frame and concurrent lifecycle tests. */
  concurrent_reconnect_and_lineage_test();
  deterministic_late_frame_test(2);
  deterministic_late_frame_test(2);
  concurrent_shutdown_and_frames_test();

  puts("PASS: source-generation ownership rejected held stale frames at mux/PGIE/tracker accounting; concurrent reconnect and shutdown completed without deadlock");
  return 0;
}
