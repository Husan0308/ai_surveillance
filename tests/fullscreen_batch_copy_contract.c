/* CPU-only test of the isolated DeepStream metadata-copy path. */
#include "mosaic_preview_branch.c"
#include <json-glib/json-glib.h>

static GstBuffer *
test_batch (guint64 pts)
{
  GstBuffer *buffer = gst_buffer_new_allocate (NULL, 64, NULL);
  NvDsBatchMeta *batch = nvds_create_batch_meta (1);
  g_assert_nonnull (buffer);
  g_assert_nonnull (batch);
  batch->max_frames_in_batch = 1;
  NvDsFrameMeta *frame = nvds_acquire_frame_meta_from_pool (batch);
  NvDsObjectMeta *object = nvds_acquire_obj_meta_from_pool (batch);
  g_assert_nonnull (frame);
  g_assert_nonnull (object);
  GST_BUFFER_PTS (buffer) = pts;
  frame->source_id = 2;
  frame->pad_index = 2;
  frame->frame_num = 36;
  frame->buf_pts = pts;
  frame->source_frame_width = 3200;
  frame->source_frame_height = 1800;
  frame->pipeline_width = 1920;
  frame->pipeline_height = 1080;
  object->class_id = 0;
  object->object_id = 7;
  object->rect_params.left = 696.0f;
  object->rect_params.top = 208.0f;
  object->rect_params.width = 100.0f;
  object->rect_params.height = 103.0f;
  object->detector_bbox_info.org_bbox_coords =
      (NvBbox_Coords) { 695.0f, 207.0f, 101.0f, 104.0f };
  object->tracker_bbox_info.org_bbox_coords =
      (NvBbox_Coords) { 696.0f, 208.0f, 100.0f, 103.0f };
  object->text_params.display_text = g_strdup ("Person 7");
  nvds_add_obj_meta_to_frame (frame, object, NULL);
  nvds_add_frame_meta_to_batch (batch, frame);
  NvDsMeta *meta = gst_buffer_add_nvds_meta (buffer, batch, NULL,
      nvds_batch_meta_copy_func, nvds_batch_meta_release_func);
  g_assert_nonnull (meta);
  meta->meta_type = NVDS_BATCH_GST_META;
  return buffer;
}

static NvDsObjectMeta *
first_object (GstBuffer *buffer)
{
  NvDsBatchMeta *batch = gst_buffer_get_nvds_batch_meta (buffer);
  g_assert_nonnull (batch);
  NvDsFrameMeta *frame = batch->frame_meta_list->data;
  return frame->obj_meta_list->data;
}

static GstBuffer *
test_clone (GstBuffer *buffer, const gchar **failure)
{
  FullscreenGeometryMismatch mismatch = { 0 };
  FullscreenObjectMismatch object_mismatch = { 0 };
  GstBuffer *copy = clone_fullscreen_batch_buffer (buffer, 1, failure,
      &mismatch, &object_mismatch);
  if (!copy && mismatch.valid) {
    g_test_message ("geometry mismatch source=%u frame=%d batch=%u fields=%s "
        "original=(%u,%u,%u,%u) copied=(%u,%u,%u,%u)",
        mismatch.frame_source_id, mismatch.frame_num, mismatch.batch_id,
        fullscreen_geometry_mismatch_field_names (mismatch.mismatch_fields),
        mismatch.original_source_frame_width,
        mismatch.original_source_frame_height,
        mismatch.original_pipeline_width, mismatch.original_pipeline_height,
        mismatch.copied_source_frame_width,
        mismatch.copied_source_frame_height,
        mismatch.copied_pipeline_width, mismatch.copied_pipeline_height);
  }
  return copy;
}

static void
test_geometry_mismatch_detection_and_copy_release (void)
{
  GstBuffer *buffer = test_batch (25);
  NvDsBatchMeta *original = gst_buffer_get_nvds_batch_meta (buffer);
  NvDsBatchMeta *copied = nvds_batch_meta_copy_func (original, NULL);
  g_assert_nonnull (copied);
  NvDsFrameMeta *original_frame = original->frame_meta_list->data;
  NvDsFrameMeta *copied_frame = copied->frame_meta_list->data;

  /* Confirm the NVIDIA callback's actual behavior before the branch repairs
   * only the two omitted streammux dimensions from this matching frame. */
  g_assert_cmpuint (copied_frame->source_frame_width, ==, 3200);
  g_assert_cmpuint (copied_frame->source_frame_height, ==, 1800);
  g_assert_cmpuint (copied_frame->pipeline_width, ==, 0);
  g_assert_cmpuint (copied_frame->pipeline_height, ==, 0);
  restore_copied_pipeline_geometry (original_frame, copied_frame);
  g_assert_cmpuint (fullscreen_geometry_mismatch_fields (original_frame,
      copied_frame), ==, 0);

  copied_frame->source_frame_width++;
  guint mismatch_fields = fullscreen_geometry_mismatch_fields (original_frame,
      copied_frame);
  g_assert_cmpuint (mismatch_fields, ==,
      FULLSCREEN_GEOMETRY_SOURCE_WIDTH_CHANGED);
  gchar *failed_fields = fullscreen_geometry_mismatch_field_names (
      mismatch_fields);
  g_assert_cmpstr (failed_fields, ==, "source_frame_width");
  g_free (failed_fields);
  copied_frame->source_frame_width = original_frame->source_frame_width;
  copied_frame->pipeline_width++;
  mismatch_fields = fullscreen_geometry_mismatch_fields (original_frame,
      copied_frame);
  g_assert_cmpuint (mismatch_fields, ==,
      FULLSCREEN_GEOMETRY_PIPELINE_WIDTH_CHANGED);
  failed_fields = fullscreen_geometry_mismatch_field_names (mismatch_fields);
  g_assert_cmpstr (failed_fields, ==, "pipeline_width");
  g_free (failed_fields);
  nvds_batch_meta_release_func (copied, NULL);
  gst_buffer_unref (buffer);
}

static void
test_six_source_batch (void)
{
  GstBuffer *buffer = gst_buffer_new_allocate (NULL, 64, NULL);
  NvDsBatchMeta *batch = nvds_create_batch_meta (6);
  g_assert_nonnull (buffer);
  g_assert_nonnull (batch);
  batch->max_frames_in_batch = 6;
  GST_BUFFER_PTS (buffer) = 400;
  for (guint source = 0; source < 6; source++) {
    NvDsFrameMeta *frame = nvds_acquire_frame_meta_from_pool (batch);
    NvDsObjectMeta *object = nvds_acquire_obj_meta_from_pool (batch);
    g_assert_nonnull (frame);
    g_assert_nonnull (object);
    frame->source_id = source;
    frame->pad_index = source;
    frame->frame_num = 36 + source;
    frame->buf_pts = 400 + source;
    frame->source_frame_width = source == 2 || source == 5 ? 3200 : 2560;
    frame->source_frame_height = source == 2 || source == 5 ? 1800 : 1440;
    frame->pipeline_width = 1920;
    frame->pipeline_height = 1080;
    object->object_id = source;
    object->rect_params.left = 100.0f + source;
    object->detector_bbox_info.org_bbox_coords =
        (NvBbox_Coords) { 10.0f + source, 20.0f, 30.0f, 40.0f };
    object->tracker_bbox_info.org_bbox_coords =
        (NvBbox_Coords) { 11.0f + source, 21.0f, 31.0f, 41.0f };
    object->text_params.display_text = g_strdup_printf ("Person %u", source);
    nvds_add_obj_meta_to_frame (frame, object, NULL);
    nvds_add_frame_meta_to_batch (batch, frame);
  }
  NvDsMeta *meta = gst_buffer_add_nvds_meta (buffer, batch, NULL,
      nvds_batch_meta_copy_func, nvds_batch_meta_release_func);
  g_assert_nonnull (meta);
  meta->meta_type = NVDS_BATCH_GST_META;
  const gchar *failure = NULL;
  GstBuffer *copy = test_clone (buffer, &failure);
  g_assert_nonnull (copy);
  g_assert_cmpstr (failure, ==, "OK");
  NvDsBatchMeta *copied = gst_buffer_get_nvds_batch_meta (copy);
  g_assert_cmpuint (copied->num_frames_in_batch, ==, 6);
  NvDsMetaList *old = batch->frame_meta_list;
  NvDsMetaList *new = copied->frame_meta_list;
  for (; old && new; old = old->next, new = new->next) {
    NvDsFrameMeta *a = old->data;
    NvDsFrameMeta *b = new->data;
    NvDsObjectMeta *original = a->obj_meta_list->data;
    NvDsObjectMeta *duplicate = b->obj_meta_list->data;
    g_assert_cmpuint (a->source_id, ==, b->source_id);
    g_assert_cmpuint (b->source_frame_width, ==, a->source_frame_width);
    g_assert_cmpuint (b->source_frame_height, ==, a->source_frame_height);
    g_assert_cmpuint (b->pipeline_width, ==, a->pipeline_width);
    g_assert_cmpuint (b->pipeline_height, ==, a->pipeline_height);
    original->rect_params.left = 999.0f;
    g_assert_cmpfloat (duplicate->rect_params.left, ==, 100.0f + b->source_id);
    original->detector_bbox_info.org_bbox_coords.left = 999.0f;
    original->tracker_bbox_info.org_bbox_coords.left = 998.0f;
    g_assert_cmpfloat (duplicate->detector_bbox_info.org_bbox_coords.left,
        ==, 10.0f + b->source_id);
    g_assert_cmpfloat (duplicate->tracker_bbox_info.org_bbox_coords.left,
        ==, 11.0f + b->source_id);
    g_assert_cmpuint (duplicate->object_id, ==, b->source_id);
  }
  g_assert_null (old);
  g_assert_null (new);
  gst_buffer_unref (buffer);
  gst_buffer_unref (copy);
}

static gboolean
same_object_copy_signature (const NvDsObjectMeta *a, const NvDsObjectMeta *b)
{
  return a && b && a->class_id == b->class_id &&
      a->unique_component_id == b->unique_component_id &&
      a->confidence == b->confidence &&
      a->tracker_confidence == b->tracker_confidence &&
      a->rect_params.left == b->rect_params.left &&
      a->rect_params.top == b->rect_params.top &&
      a->rect_params.width == b->rect_params.width &&
      a->rect_params.height == b->rect_params.height &&
      same_bbox_coords (&a->detector_bbox_info.org_bbox_coords,
          &b->detector_bbox_info.org_bbox_coords) &&
      same_bbox_coords (&a->tracker_bbox_info.org_bbox_coords,
          &b->tracker_bbox_info.org_bbox_coords) &&
      g_strcmp0 (a->text_params.display_text,
          b->text_params.display_text) == 0;
}

static void
copy_object_signature (NvDsObjectMeta *destination,
    const NvDsObjectMeta *source)
{
  destination->class_id = source->class_id;
  destination->unique_component_id = source->unique_component_id;
  destination->confidence = source->confidence;
  destination->tracker_confidence = source->tracker_confidence;
  destination->rect_params.left = source->rect_params.left;
  destination->rect_params.top = source->rect_params.top;
  destination->rect_params.width = source->rect_params.width;
  destination->rect_params.height = source->rect_params.height;
  destination->detector_bbox_info.org_bbox_coords =
      source->detector_bbox_info.org_bbox_coords;
  destination->tracker_bbox_info.org_bbox_coords =
      source->tracker_bbox_info.org_bbox_coords;
  g_free (destination->text_params.display_text);
  destination->text_params.display_text = g_strdup (
      source->text_params.display_text);
}

static void
test_deepstream_object_id_copy_and_list_order (void)
{
  static const guint64 object_ids[] = {
    0,
    1,
    2,
    3,
    G_GUINT64_CONSTANT (0x100000001),
    G_GUINT64_CONSTANT (0x8000000000000001),
    UNTRACKED_OBJECT_ID
  };
  GstBuffer *buffer = gst_buffer_new_allocate (NULL, 64, NULL);
  NvDsBatchMeta *batch = nvds_create_batch_meta (6);
  g_assert_nonnull (buffer);
  g_assert_nonnull (batch);
  batch->max_frames_in_batch = 6;
  GST_BUFFER_PTS (buffer) = 900;

  for (guint source = 0; source < 6; source++) {
    NvDsFrameMeta *frame = nvds_acquire_frame_meta_from_pool (batch);
    g_assert_nonnull (frame);
    frame->source_id = source;
    frame->pad_index = source;
    frame->frame_num = 100 + source;
    frame->batch_id = source;
    frame->buf_pts = 900 + source;
    frame->source_frame_width = source % 2 ? 2560 : 3200;
    frame->source_frame_height = source % 2 ? 1440 : 1800;
    frame->pipeline_width = 1920;
    frame->pipeline_height = 1080;

    for (guint position = 0; position < G_N_ELEMENTS (object_ids); position++) {
      NvDsObjectMeta *object = nvds_acquire_obj_meta_from_pool (batch);
      g_assert_nonnull (object);
      object->object_id = object_ids[position];
      object->class_id = 0;  /* Seven Person objects with distinct geometry. */
      object->unique_component_id = 1;
      object->confidence = 0.5f + 0.01f * position;
      object->tracker_confidence = 0.9f - 0.01f * position;
      object->rect_params.left = 10.0f * source + position;
      object->rect_params.top = 20.0f + position;
      object->rect_params.width = 30.0f + position;
      object->rect_params.height = 40.0f + position;
      object->detector_bbox_info.org_bbox_coords = (NvBbox_Coords) {
        1.0f + position, 2.0f + position, 3.0f + position, 4.0f + position
      };
      object->tracker_bbox_info.org_bbox_coords = (NvBbox_Coords) {
        5.0f + position, 6.0f + position, 7.0f + position, 8.0f + position
      };
      object->text_params.display_text = g_strdup_printf (
          "Person source=%u position=%u id=%" G_GUINT64_FORMAT,
          source, position, object_ids[position]);
      nvds_add_obj_meta_to_frame (frame, object, NULL);
    }
    nvds_add_frame_meta_to_batch (batch, frame);
  }

  NvDsMeta *meta = gst_buffer_add_nvds_meta (buffer, batch, NULL,
      nvds_batch_meta_copy_func, nvds_batch_meta_release_func);
  g_assert_nonnull (meta);
  meta->meta_type = NVDS_BATCH_GST_META;

  NvDsBatchMeta *direct_copy = nvds_batch_meta_copy_func (batch, NULL);
  g_assert_nonnull (direct_copy);
  gboolean object_lists_reordered = FALSE;
  NvDsMetaList *original_frame_node = batch->frame_meta_list;
  NvDsMetaList *copied_frame_node = direct_copy->frame_meta_list;
  for (guint source = 0; source < 6; source++,
      original_frame_node = original_frame_node->next,
      copied_frame_node = copied_frame_node->next) {
    NvDsFrameMeta *original_frame = original_frame_node->data;
    NvDsFrameMeta *copied_frame = copied_frame_node->data;
    g_assert_cmpuint (original_frame->source_id, ==, source);
    g_assert_cmpuint (copied_frame->source_id, ==, source);
    NvDsMetaList *original_object_node = original_frame->obj_meta_list;
    NvDsMetaList *copied_object_node = copied_frame->obj_meta_list;
    for (guint position = 0; position < G_N_ELEMENTS (object_ids); position++,
        original_object_node = original_object_node->next,
        copied_object_node = copied_object_node->next) {
      NvDsObjectMeta *original_object = original_object_node->data;
      NvDsObjectMeta *copied_object = copied_object_node->data;
      g_assert_nonnull (original_object);
      g_assert_nonnull (copied_object);
      g_print ("DeepStream 9.1 copy source=%u frame=%d batch=%u object_pos=%u original_id=%" G_GUINT64_FORMAT " copied_id=%" G_GUINT64_FORMAT " original_class=%d copied_class=%d\n",
          source, original_frame->frame_num, original_frame->batch_id,
          position, original_object->object_id, copied_object->object_id,
          original_object->class_id, copied_object->class_id);
      g_assert_true (original_object != copied_object);
      if (!same_object_copy_signature (original_object, copied_object))
        object_lists_reordered = TRUE;
    }
    g_assert_null (original_object_node);
    g_assert_null (copied_object_node);

    gboolean copied_positions_used[G_N_ELEMENTS (object_ids)] = { FALSE };
    original_object_node = original_frame->obj_meta_list;
    for (guint original_position = 0; original_position <
        G_N_ELEMENTS (object_ids); original_position++,
        original_object_node = original_object_node->next) {
      NvDsObjectMeta *original_object = original_object_node->data;
      NvDsObjectMeta *matched_copy = NULL;
      guint matches = 0;
      guint matched_position = 0;
      copied_object_node = copied_frame->obj_meta_list;
      for (guint copied_position = 0; copied_position <
          G_N_ELEMENTS (object_ids); copied_position++,
          copied_object_node = copied_object_node->next) {
        NvDsObjectMeta *candidate = copied_object_node->data;
        if (same_object_copy_signature (original_object, candidate)) {
          matched_copy = candidate;
          matched_position = copied_position;
          matches++;
        }
      }
      g_assert_cmpuint (matches, ==, 1);
      g_assert_false (copied_positions_used[matched_position]);
      copied_positions_used[matched_position] = TRUE;
      g_print ("DeepStream 9.1 correspondence source=%u frame=%d original_pos=%u copied_pos=%u id=%" G_GUINT64_FORMAT " copied_id=%" G_GUINT64_FORMAT "\n",
          source, original_frame->frame_num, original_position,
          matched_position, original_object->object_id, matched_copy->object_id);
      g_assert_cmpuint (original_object->object_id, ==,
          object_ids[G_N_ELEMENTS (object_ids) - 1 - original_position]);
      g_assert_cmpuint (matched_copy->object_id, ==, original_object->object_id);
    }
    for (guint copied_position = 0; copied_position <
        G_N_ELEMENTS (object_ids); copied_position++)
      g_assert_true (copied_positions_used[copied_position]);
  }
  g_assert_null (original_frame_node);
  g_assert_null (copied_frame_node);

  /* A genuine ID mutation is still rejected after a unique, non-ID match. */
  NvDsFrameMeta *first_original_frame = batch->frame_meta_list->data;
  NvDsFrameMeta *first_copied_frame = direct_copy->frame_meta_list->data;
  NvDsObjectMeta *first_original_object =
      first_original_frame->obj_meta_list->data;
  NvDsObjectMeta *first_copied_match = NULL;
  guint first_copied_position = 0;
  guint object_position = 0;
  for (NvDsMetaList *node = first_copied_frame->obj_meta_list; node;
       node = node->next, object_position++) {
    NvDsObjectMeta *candidate = node->data;
    if (same_object_copy_signature (first_original_object, candidate)) {
      first_copied_match = candidate;
      first_copied_position = object_position;
    }
  }
  g_assert_nonnull (first_copied_match);
  const guint64 genuine_id = first_original_object->object_id;
  const guint64 altered_id = G_GUINT64_CONSTANT (0x10000000002);
  first_copied_match->object_id = altered_id;
  const gchar *mismatch_code = NULL;
  FullscreenObjectMismatch id_mismatch = { 0 };
  g_assert_false (compare_fullscreen_frame_objects (buffer, 44,
      first_original_frame, first_copied_frame, &mismatch_code, &id_mismatch));
  g_assert_cmpstr (mismatch_code, ==, "OBJECT_ID_CHANGED");
  g_assert_true (id_mismatch.valid);
  g_assert_cmpuint (id_mismatch.selection_generation, ==, 44);
  g_assert_cmpuint (id_mismatch.source_id, ==, 0);
  g_assert_cmpint (id_mismatch.frame_num, ==, 100);
  g_assert_cmpuint (id_mismatch.batch_id, ==, 0);
  g_assert_cmpuint (id_mismatch.original_position, ==, 0);
  g_assert_true (id_mismatch.copied_position_valid);
  g_assert_cmpuint (id_mismatch.copied_position, ==, first_copied_position);
  g_assert_cmpuint (id_mismatch.original_object_id, ==, genuine_id);
  g_assert_cmpuint (id_mismatch.copied_object_id, ==, altered_id);
  first_copied_match->object_id = genuine_id;

  /* Ambiguous duplicate signatures are rejected instead of guessed. */
  NvDsObjectMeta *unique_copy = first_copied_match;
  NvDsObjectMeta *duplicate_candidate =
      first_copied_frame->obj_meta_list->data;
  g_assert_true (unique_copy != duplicate_candidate);
  copy_object_signature (duplicate_candidate, unique_copy);
  mismatch_code = NULL;
  memset (&id_mismatch, 0, sizeof (id_mismatch));
  g_assert_false (compare_fullscreen_frame_objects (buffer, 45,
      first_original_frame, first_copied_frame, &mismatch_code, &id_mismatch));
  g_assert_cmpstr (mismatch_code, ==, "OBJECT_CORRESPONDENCE_AMBIGUOUS");

  nvds_batch_meta_release_func (direct_copy, NULL);

  g_assert_true (object_lists_reordered);
  /* The branch comparison must follow metadata identity across the observed
   * reversed object-list order, preserving the real IDs without rewriting. */
  const gchar *failure = NULL;
  GstBuffer *branch_copy = test_clone (buffer, &failure);
  g_assert_nonnull (branch_copy);
  g_assert_cmpstr (failure, ==, "OK");
  NvDsBatchMeta *branch_batch = gst_buffer_get_nvds_batch_meta (branch_copy);
  NvDsMetaList *original_frame_check_node = batch->frame_meta_list;
  NvDsMetaList *branch_frame_node = branch_batch->frame_meta_list;
  for (guint source = 0; source < 6; source++,
      original_frame_check_node = original_frame_check_node->next,
      branch_frame_node = branch_frame_node->next) {
    NvDsFrameMeta *original_frame = original_frame_check_node->data;
    NvDsFrameMeta *branch_frame = branch_frame_node->data;
    g_assert_cmpuint (original_frame->source_id, ==, source);
    g_assert_cmpuint (branch_frame->source_id, ==, source);
    for (NvDsMetaList *old_node = original_frame->obj_meta_list; old_node;
         old_node = old_node->next) {
      NvDsObjectMeta *original = old_node->data;
      NvDsObjectMeta *match = NULL;
      guint matches = 0;
      for (NvDsMetaList *new_node = branch_frame->obj_meta_list; new_node;
           new_node = new_node->next) {
        NvDsObjectMeta *candidate = new_node->data;
        if (same_object_copy_signature (original, candidate)) {
          match = candidate;
          matches++;
        }
      }
      g_assert_cmpuint (matches, ==, 1);
      g_assert_true (match != original);
      g_assert_cmpuint (match->object_id, ==, original->object_id);
      if (original->text_params.display_text)
        g_assert_true (match->text_params.display_text !=
            original->text_params.display_text);

      const guint64 saved_id = original->object_id;
      const gfloat saved_left = original->rect_params.left;
      const gfloat saved_detector_left =
          original->detector_bbox_info.org_bbox_coords.left;
      const gfloat saved_tracker_left =
          original->tracker_bbox_info.org_bbox_coords.left;
      original->object_id ^= G_GUINT64_CONSTANT (0x10000000000);
      original->rect_params.left += 1000.0f;
      original->detector_bbox_info.org_bbox_coords.left += 1000.0f;
      original->tracker_bbox_info.org_bbox_coords.left += 1000.0f;
      g_assert_cmpuint (match->object_id, ==, saved_id);
      g_assert_cmpfloat (match->rect_params.left, ==, saved_left);
      g_assert_cmpfloat (match->detector_bbox_info.org_bbox_coords.left, ==,
          saved_detector_left);
      g_assert_cmpfloat (match->tracker_bbox_info.org_bbox_coords.left, ==,
          saved_tracker_left);
      original->object_id = saved_id;
      original->rect_params.left = saved_left;
      original->detector_bbox_info.org_bbox_coords.left = saved_detector_left;
      original->tracker_bbox_info.org_bbox_coords.left = saved_tracker_left;
    }
  }
  g_assert_null (original_frame_check_node);
  g_assert_null (branch_frame_node);
  gst_buffer_unref (branch_copy);
  gst_buffer_unref (buffer);
}

static void
test_source_generation_snapshot_serialization (void)
{
  GstBuffer *buffer = test_batch (401);
  NvDsFrameMeta *frame = gst_buffer_get_nvds_batch_meta (buffer)->frame_meta_list->data;
  g_assert_cmpuint (frame->source_id, ==, 2);

  for (guint64 generation = 0; generation <= 2; generation++) {
    FullscreenFrameIdentity identity = { 0 };
    identity.source_id = frame->source_id;
    identity.source_frame_num = frame->frame_num;
    identity.source_pts = frame->buf_pts;
    identity.source_pts_valid = TRUE;
    identity.source_frame_sequence = 17 + generation;
    identity.source_generation = generation;
    identity.source_generation_valid = TRUE;
    identity.selection_generation = 9;
    identity.branch_pts = 700 + generation;
    identity.source_objects_json = "[]";
    identity.fullscreen_objects_json = "[]";
    gchar *snapshot = make_fullscreen_snapshot (&identity);
    gchar *expected = g_strdup_printf (
        "\"source_generation_valid\":true,\"source_generation\":%"
        G_GUINT64_FORMAT, generation);
    g_assert_nonnull (strstr (snapshot, "\"snapshot_schema_version\":2"));
    g_assert_nonnull (strstr (snapshot, "\"selection_generation\":9"));
    g_assert_nonnull (strstr (snapshot, expected));
    JsonParser *parser = json_parser_new ();
    GError *error = NULL;
    g_assert_true (json_parser_load_from_data (parser, snapshot, -1, &error));
    g_assert_no_error (error);
    JsonObject *snapshot_object = json_node_get_object (
        json_parser_get_root (parser));
    g_assert_cmpint (json_object_get_int_member (snapshot_object,
        "snapshot_schema_version"), ==, 2);
    g_assert_cmpuint (json_object_get_int_member (snapshot_object,
        "source_id"), ==, 2);
    g_assert_true (json_object_get_boolean_member (snapshot_object,
        "source_generation_valid"));
    g_assert_cmpint (json_object_get_int_member (snapshot_object,
        "source_generation"), ==, generation);
    g_object_unref (parser);
    g_free (expected);
    g_free (snapshot);

    gchar *objects = serialize_fullscreen_objects (frame, frame->source_id,
        frame->frame_num, frame->buf_pts, TRUE, generation, 1920, 1080,
        "post_tracker_rect_params", NULL);
    expected = g_strdup_printf (
        "\"source_generation_valid\":true,\"source_generation\":%"
        G_GUINT64_FORMAT, generation);
    g_assert_nonnull (strstr (objects, expected));
    parser = json_parser_new ();
    error = NULL;
    g_assert_true (json_parser_load_from_data (parser, objects, -1, &error));
    g_assert_no_error (error);
    JsonArray *object_rows = json_node_get_array (json_parser_get_root (parser));
    g_assert_cmpuint (json_array_get_length (object_rows), ==, 1);
    JsonObject *person = json_array_get_object_element (object_rows, 0);
    g_assert_cmpuint (json_object_get_int_member (person, "source_id"), ==, 2);
    g_assert_true (json_object_get_boolean_member (person,
        "source_generation_valid"));
    g_assert_cmpint (json_object_get_int_member (person, "source_generation"),
        ==, generation);
    g_object_unref (parser);
    g_free (expected);
    g_free (objects);
  }

  FullscreenFrameIdentity missing = { 0 };
  missing.source_id = 2;
  missing.source_frame_sequence = 1;
  missing.selection_generation = 9;
  missing.source_generation = 0; /* Not serialized while invalid. */
  missing.source_generation_valid = FALSE;
  missing.source_objects_json = "[]";
  missing.fullscreen_objects_json = "[]";
  gchar *snapshot = make_fullscreen_snapshot (&missing);
  g_assert_nonnull (strstr (snapshot,
      "\"source_generation_valid\":false,\"source_generation\":null"));
  g_free (snapshot);
  gst_buffer_unref (buffer);
}

int
main (int argc, char **argv)
{
  gst_init (&argc, &argv);
  test_source_generation_snapshot_serialization ();
  test_six_source_batch ();
  test_deepstream_object_id_copy_and_list_order ();
  test_geometry_mismatch_detection_and_copy_release ();
  const gchar *failure = NULL;
  GstBuffer *invalid = gst_buffer_new_allocate (NULL, 8, NULL);
  g_assert_null (test_clone (invalid, &failure));
  g_assert_cmpstr (failure, ==, "SOURCE_PTS_INVALID");
  gst_buffer_unref (invalid);

  invalid = gst_buffer_new_allocate (NULL, 8, NULL);
  GST_BUFFER_PTS (invalid) = 1;
  g_assert_null (test_clone (invalid, &failure));
  g_assert_cmpstr (failure, ==, "SOURCE_BATCH_META_MISSING");
  gst_buffer_unref (invalid);

  invalid = test_batch (2);
  NvDsMeta *invalid_nvds_meta = NULL;
  g_assert_cmpuint (count_nvds_batch_attachments (invalid,
      &invalid_nvds_meta), ==, 1);
  invalid_nvds_meta->copyfunc = NULL;
  g_assert_null (test_clone (invalid, &failure));
  g_assert_cmpstr (failure, ==, "SOURCE_META_COPY_CALLBACK_MISSING");
  gst_buffer_unref (invalid);

  invalid = test_batch (3);
  gst_buffer_get_nvds_batch_meta (invalid)->num_frames_in_batch = 0;
  g_assert_null (test_clone (invalid, &failure));
  g_assert_cmpstr (failure, ==, "SOURCE_FRAME_LIST_COUNT_MISMATCH");
  gst_buffer_unref (invalid);

  invalid = test_batch (4);
  ((NvDsFrameMeta *) gst_buffer_get_nvds_batch_meta (invalid)->frame_meta_list->data)->num_obj_meta = 2;
  g_assert_null (test_clone (invalid, &failure));
  g_assert_cmpstr (failure, ==, "FRAME_OBJECT_COUNT_CHANGED");
  gst_buffer_unref (invalid);

  MosaicPreview preview = { 0 };
  g_mutex_init (&preview.mutex);
  g_queue_init (&preview.fullscreen_batch_copies);
  g_atomic_int_set (&preview.fullscreen_selected_source, 2);
  g_atomic_int_set (&preview.fullscreen_pending_source, -1);
  g_atomic_int_set (&preview.fullscreen_selection_generation, 7);

  GstBuffer *original = test_batch (100);
  GstBuffer *copy = test_clone (original, &failure);
  g_assert_nonnull (copy);
  g_assert_cmpstr (failure, ==, "OK");
  g_assert_true (gst_buffer_peek_memory (original, 0) ==
      gst_buffer_peek_memory (copy, 0));
  g_assert_nonnull (gst_buffer_get_parent_buffer_meta (copy));
  g_assert_true (first_object (original) != first_object (copy));
  first_object (original)->rect_params.left = 1512.0f;
  g_assert_cmpfloat (first_object (copy)->rect_params.left, ==, 696.0f);
  first_object (original)->detector_bbox_info.org_bbox_coords.left = 1512.0f;
  first_object (original)->tracker_bbox_info.org_bbox_coords.left = 1513.0f;
  g_assert_cmpfloat (first_object (copy)->detector_bbox_info.org_bbox_coords.left,
      ==, 695.0f);
  g_assert_cmpfloat (first_object (copy)->tracker_bbox_info.org_bbox_coords.left,
      ==, 696.0f);
  gst_buffer_unref (copy);
  first_object (original)->rect_params.left = 696.0f;

  GstPadProbeInfo info = { 0 };
  info.type = GST_PAD_PROBE_TYPE_BUFFER;
  info.data = original;
  g_assert_cmpint (fullscreen_analytics_probe (NULL, &info, &preview), ==,
      GST_PAD_PROBE_OK);
  first_object (original)->rect_params.left = 1512.0f;
  const gchar *miss_code = NULL;
  g_assert_null (take_fullscreen_batch_copy (&preview, original, 3, 7,
      &miss_code));
  g_assert_cmpstr (miss_code, ==, "SELECTED_SOURCE_MISMATCH");
  g_assert_null (take_fullscreen_batch_copy (&preview, original, 2, 6,
      &miss_code));
  g_assert_cmpstr (miss_code, ==, "SELECTION_GENERATION_MISMATCH");
  copy = take_fullscreen_batch_copy (&preview, original, 2, 7, &miss_code);
  g_assert_nonnull (copy);
  g_assert_cmpfloat (first_object (copy)->rect_params.left, ==, 696.0f);
  g_assert_cmpuint (first_object (copy)->object_id, ==, 7);
  gst_buffer_unref (copy);

  info.data = original;
  fullscreen_analytics_probe (NULL, &info, &preview);
  g_atomic_int_set (&preview.fullscreen_selection_generation, 8);
  g_assert_null (take_fullscreen_batch_copy (&preview, original, 2, 7,
      &miss_code));
  g_assert_cmpstr (miss_code, ==, "SELECTION_GENERATION_MISMATCH");
  g_assert_cmpuint (g_queue_get_length (&preview.fullscreen_batch_copies), ==, 1);
  clear_fullscreen_batch_copies_locked (&preview);

  /* The copied buffer's parent reference must keep source batch metadata alive. */
  original = test_batch (500);
  copy = test_clone (original, &failure);
  g_assert_nonnull (copy);
  gst_buffer_unref (original);
  g_assert_cmpfloat (first_object (copy)->rect_params.left, ==, 696.0f);
  g_assert_cmpfloat (first_object (copy)->tracker_bbox_info.org_bbox_coords.left,
      ==, 696.0f);
  gst_buffer_unref (copy);

  g_atomic_int_set (&preview.fullscreen_selection_generation, 9);
  GstBuffer *evicted = test_batch (150);
  GstBuffer *other1 = test_batch (200);
  GstBuffer *other2 = test_batch (300);
  info.data = evicted; fullscreen_analytics_probe (NULL, &info, &preview);
  info.data = other1; fullscreen_analytics_probe (NULL, &info, &preview);
  info.data = other2; fullscreen_analytics_probe (NULL, &info, &preview);
  g_assert_cmpuint (g_queue_get_length (&preview.fullscreen_batch_copies), ==, 2);
  g_assert_null (take_fullscreen_batch_copy (&preview, evicted, 2, 9,
      &miss_code));
  g_assert_cmpstr (miss_code, ==, "EXACT_GST_BUFFER_IDENTITY_MISMATCH");
  copy = take_fullscreen_batch_copy (&preview, other2, 2, 9, &miss_code);
  g_assert_nonnull (copy);
  gst_buffer_unref (copy);
  clear_fullscreen_batch_copies_locked (&preview);
  gst_buffer_unref (evicted);
  gst_buffer_unref (other1);
  gst_buffer_unref (other2);
  g_mutex_clear (&preview.mutex);
  g_print ("PASS: independent metadata, shared video, exact buffer identity, generation and bounded queue\n");
  return 0;
}
