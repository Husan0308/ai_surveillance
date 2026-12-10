from __future__ import annotations

import pytest

from pathlib import Path

from src.detection.live_config import Camera, build_app_config
from src.runtime.live_launcher import _docker_args
from src.ipc.mosaic_preview_ipc_v1 import mosaic_label_layout
from native.deepstream.prepare_mosaic_viewer_build import prepare, patch_live_monitor_text
from src.ipc.mosaic_preview_ipc_v1 import (
    CONTAINER_MOSAIC_FULLSCREEN_PREVIEW_PATH,
    CONTAINER_MOSAIC_FULLSCREEN_REQUEST_PATH,
)


def _cameras():
    channels = (101, 201, 301, 601, 501, 401)
    return [
        Camera(f"CAM-{i + 1:02d}", f"rtsp://nvr.invalid/Streaming/Channels/{channel}",
               "fixture-user", "fixture-password")
        for i, channel in enumerate(channels)
    ]


def _main_init_fixture():
    return (
        "  for (i = 0; i < num_instances; i++) {\n"
        "    if (!six_live_prepare (appCtx[i]) || !create_pipeline (appCtx[i], NULL,\n"
        "            all_bbox_generated, perf_cb, overlay_graphics) || !six_live_attach (appCtx[i])) {\n"
        '      NVGSTDS_ERR_MSG_V ("Failed to create pipeline");\n'
        "      return_value = -1;\n"
        "      goto done;\n"
        "    }\n"
        "  }\n"
    )


def _monitor_fixture():
    return (
        "static gboolean attach_probe (GstElement *element,const gchar *name,GstPadProbeCallback cb,guint stage) {\n"
        "  if(!element)return FALSE;\n"
        "  GstPad *pad=gst_element_get_static_pad(element,name);\n"
        "  if(!pad)return FALSE;\n"
        "  gulong id=gst_pad_add_probe(pad,GST_PAD_PROBE_TYPE_BUFFER,cb,GUINT_TO_POINTER(stage),NULL);gst_object_unref(pad);return id!=0;\n"
        "}\n"
        "gboolean six_live_attach (AppCtx *app) {\n"
        " if(!enabled)return TRUE;\n"
        " if (cfg->camera_id != i+1 || !cfg->uri) goto fail;\n"
        ' g_string_append_printf(line,"camera_id=CAM-%02u",i+1);\n'
        '  if(!attach_probe(app->pipeline.multi_src_bin.streammux,"src",metadata_probe,1) ||\n'
        '     !attach_probe(app->pipeline.common_elements.primary_gie_bin.primary_gie,"src",metadata_probe,2) ||\n'
        '     !attach_probe(app->pipeline.common_elements.tracker_bin.tracker,"src",metadata_probe,3) ||\n'
        '     (!mosaic_preview_labels_enabled() && !attach_probe(app->pipeline.instance_bins[0].osd_bin.nvosd,"sink",labels_probe,0)))return FALSE;\n'
        "  display_sink=app->pipeline.instance_bins[0].sink_bin.sub_bins[0].sink;\n"
        '  if(!display_sink || !g_str_has_prefix(G_OBJECT_TYPE_NAME(display_sink),"GstEgl")) {\n'
        "    /* Factory identity is authoritative; type names vary between builds. */\n"
        "    GstElementFactory *factory=display_sink?gst_element_get_factory(display_sink):NULL;\n"
        '    if(!factory || g_strcmp0(gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)),"nveglglessink"))return FALSE;\n'
        "  }\n"
        " return TRUE;\n}\n"
    )


def test_default_live_config_and_launcher_roll_back_to_canonical_path(tmp_path):
    text, manifest = build_app_config(_cameras())
    assert "[sink0]\nenable=1\ntype=2\nsync=0\nqos=0" in text
    assert "[tiled-display]\nenable=1\nrows=2\ncolumns=3\nwidth=1920\nheight=1080" in text
    assert "[streammux]\ngpu-id=0\nbatch-size=6\nlive-source=1\nbatched-push-timeout=50000\nwidth=1920\nheight=1080" in text
    assert manifest["layout"]["height"] == 1080
    argv = _docker_args("pinned-image", tmp_path, "restricted-net", ":0",
                        tmp_path / "xauth", "normal")
    command = " ".join(argv)
    assert "exec deepstream-app -c /run/live/app.txt --tiledtext" in command
    assert "V11_UI_MOSAIC_PREVIEW_ENABLE" not in command
    assert "mosaic_preview_v1.bin" not in command


def test_mosaic_config_uses_official_fakesink_without_changing_processing():
    text, manifest = build_app_config(_cameras(), mosaic_preview=True)
    assert "batch-size=6" in text and "rows=2\ncolumns=3" in text
    assert "[tiled-display]\nenable=1\nrows=2\ncolumns=3\nwidth=1920\nheight=720" in text
    assert "[streammux]\ngpu-id=0\nbatch-size=6\nlive-source=1\nbatched-push-timeout=50000\nwidth=1920\nheight=1080" in text
    assert "type=1\nsync=0\nqos=0" in text
    assert "ll-config-file=" in text and "tracker-width=960" in text
    assert "display-tracking-id=1" in text and "[osd]\nenable=1" in text
    assert manifest["source_indices"] == list(range(6))
    assert manifest["layout"] == {"rows": 2, "columns": 3, "width": 1920, "height": 720}
    manifest_mapping = dict(zip(manifest["source_indices"], manifest["cameras"]))
    assert [entry[:2] for entry in mosaic_label_layout(manifest_mapping)] == [
        (source_id, f"CAM-{source_id + 1:02d}") for source_id in range(6)
    ]


def test_mosaic_docker_path_is_opt_in_private_and_does_not_mount_x11(tmp_path):
    binary = tmp_path / "deepstream-app-mosaic"
    binary.write_bytes(b"fixture")
    slot = tmp_path / "mosaic.bin"
    slot.write_bytes(b"fixture")
    argv = _docker_args("pinned-image", tmp_path, "restricted-net", None, None,
                        "mosaic", binary, slot)
    command = " ".join(argv)
    assert "exec /opt/live/deepstream-app-mosaic -c /run/live/app.txt --tiledtext" in command
    assert "V11_UI_MOSAIC_PREVIEW_ENABLE=1" in command
    assert "V11_UI_MOSAIC_PREVIEW_RATE_FPS=10" in command
    assert "V11_UI_FULLSCREEN_PREVIEW_ENABLE=1" in command
    assert f"V11_UI_FULLSCREEN_PREVIEW_PATH={CONTAINER_MOSAIC_FULLSCREEN_PREVIEW_PATH}" in command
    assert f"V11_UI_FULLSCREEN_REQUEST_PATH={CONTAINER_MOSAIC_FULLSCREEN_REQUEST_PATH}" in command
    assert "DISPLAY=" not in command and "/tmp/.X11-unix" not in command
    assert "--network restricted-net" in command
    assert "--read-only" in argv and "--cap-drop=ALL" in argv


def test_selected_fullscreen_uses_correlated_source_identity_and_native_tiler_show_source():
    source = (Path(__file__).resolve().parents[1] /
              "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    assert "app_ctx->pipeline.common_elements.tee" in source
    assert 'gst_element_factory_make ("nvmultistreamtiler"' in source
    assert '"show-source", pending' in source
    assert '"width", FULLSCREEN_WIDTH' in source
    assert '"height", FULLSCREEN_HEIGHT' in source
    assert '"rows", 1u, "columns", 1u' in source
    assert 'g_object_set (preview->fullscreen_valve, "drop", TRUE' in source
    assert '"leaky", 2' in source
    assert 'create_osd_bin (&app_ctx->config.osd_config' in source
    assert '"format", G_TYPE_STRING, "BGRx"' in source
    assert '"memory:NVMM"' in source
    assert "selected_frame_meta" not in source
    assert "frame_meta->source_id" in source
    assert "make_fullscreen_snapshot" in source
    assert "source_identity_stage\\\":\\\"post_tracker_pre_tiler" in source
    assert "identity_correlation\\\":\\\"gst_buffer_pts_exact" in source
    assert "source_frame_sequence" in source
    assert "take_fullscreen_identity" in source
    assert "candidate->branch_pts != output_pts" in source
    assert "selection_generation != (guint) g_atomic_int_get" in source
    assert "preview->fullscreen_valve_sink_pad, GST_PAD_PROBE_TYPE_BUFFER" in source
    assert "preview->fullscreen_tiler_sink_pad, GST_PAD_PROBE_TYPE_BUFFER" in source
    assert "fullscreen_tiler_input_probe" in source
    assert "FULLSCREEN_STAGE stage=tiler_input status=buffer" in source
    assert "FULLSCREEN_STAGE_FAIL stage=tiler_input" in source
    assert "code=BATCH_META_MISSING" in source
    assert "FULLSCREEN_STAGE_FAIL stage=valve_input" in source
    assert "nvmultistreamtiler.show-source" in source
    assert "fullscreen_input_probe" in source
    assert "batch->num_frames_in_batch" in source
    assert "frame_meta->pad_index" in source
    assert "target_count == 0" in source
    assert "target_count > 1" in source
    assert "partial_batch_target_absent" in source
    assert "FULLSCREEN_STAGE_FAIL stage=show_source" in source
    assert "FULLSCREEN_STAGE stage=tiler_output status=prime_ack" in source
    assert "PRIME_BUFFER_PTS_MISMATCH" in source
    assert "OUTPUT_BATCH_META_MISSING" in source
    assert "FULLSCREEN_STAGE stage=osd_output status=buffer" in source
    assert "DISPLAY_META_POOL_EMPTY" in source
    assert "FULLSCREEN_STAGE stage=appsink status=sample" in source
    assert "FULLSCREEN_STAGE stage=ipc_publish status=published" in source
    assert "fullscreen_selection_input_logged, 0, 1" in source
    input_probe = source.split("fullscreen_input_probe (GstPad *pad", 1)[1].split(
        "static GstPadProbeReturn\nfullscreen_label_probe", 1
    )[0]
    assert input_probe.index("fullscreen_tiler_primed_source") < input_probe.index('"show-source", pending')
    assert 'g_object_set (preview->fullscreen_valve, "drop", FALSE' in input_probe
    prime_guard = input_probe.index(
        "g_atomic_int_get (&preview->fullscreen_prime_requested_source) == pending"
    )
    prime_pts_write = input_probe.index("preview->fullscreen_prime_input_pts = GST_BUFFER_PTS (buffer)")
    assert prime_guard < prime_pts_write
    assert "g_atomic_int_compare_and_exchange (\n            &preview->fullscreen_prime_requested_source, -1, pending)" in input_probe
    label_probe = source.split("fullscreen_label_probe (GstPad *pad", 1)[1].split(
        "static GstFlowReturn\nfullscreen_new_sample", 1
    )[0]
    assert "selected_frame_meta (batch" not in label_probe
    assert "batch->frame_meta_list ?" in label_probe
    assert "g_atomic_int_set (&preview->fullscreen_tiler_primed_source, pending)" in label_probe
    assert "output_pts == prime_pts" in label_probe
    assert "take_fullscreen_identity" in source
    assert "selected_frame_meta (batch, (guint) selected)" not in source
    request_tick = source.split("fullscreen_request_tick (gpointer user_data)", 1)[1].split(
        "static gboolean\nadd_fullscreen_branch", 1
    )[0]
    assert '"show-source", selected' not in request_tick
    assert "status=acknowledged" in request_tick
    assert "clear_fullscreen_identities_locked" in request_tick
    assert "fullscreen_selection_generation" in request_tick
    assert "fullscreen_selection_input_logged, 0" in request_tick
    # The fullscreen writer is only configured in the opt-in mosaic viewer.
    assert 'g_getenv ("V11_UI_FULLSCREEN_PREVIEW_ENABLE")' in source


def test_fullscreen_branch_taps_the_post_tracker_pre_tiler_batch():
    root = Path(__file__).resolve().parents[1]
    branch = (root / "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    app_path = root / ".runtime/fullscreen-quality-fix-20261026-r2/sources/apps/sample_apps/deepstream-app/deepstream_app.c"
    if not app_path.is_file():
        pytest.skip("Historical native source is not present in a fresh checkout")
    app = app_path.read_text()
    common_start = app.index("create_common_elements (NvDsConfig * config")
    common_end = app.index("static gboolean\nis_sink_available_for_source_id", common_start)
    common = app[common_start:common_end]
    tracker = common.index("pipeline->common_elements.tracker_bin.bin")
    tee = common.index("pipeline->common_elements.tee =")

    assert tracker < tee  # The common analytics tee is created after nvtracker.
    assert 'GstElement *tee = app_ctx->pipeline.common_elements.tee;' in branch
    assert 'gst_element_factory_make ("nvmultistreamtiler",\n      "fullscreen-preview-tiler")' in branch
    assert "fullscreen_input_probe" in branch


def test_fullscreen_copy_diagnostics_separate_partial_batches_and_stale_generations():
    source = (Path(__file__).resolve().parents[1] /
              "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    for code in (
        "SOURCE_BATCH_META_MISSING", "SOURCE_META_COPY_CALLBACK_MISSING",
        "COPIED_BATCH_META_MISSING", "FRAME_META_ALIAS", "OBJECT_META_ALIAS",
        "OBJECT_CORRESPONDENCE_MISSING", "OBJECT_CORRESPONDENCE_AMBIGUOUS",
        "OBJECT_MATCH_ALLOCATION_FAILED",
        "FRAME_SOURCE_ID_CHANGED", "FRAME_PAD_INDEX_CHANGED",
        "FRAME_BATCH_ID_CHANGED", "FRAME_NUMBER_CHANGED", "FRAME_PTS_CHANGED",
        "OBJECT_ID_CHANGED", "OBJECT_CLASS_ID_CHANGED",
        "DETECTOR_CONFIDENCE_CHANGED", "TRACKER_CONFIDENCE_CHANGED",
        "SOURCE_FRAME_LIST_COUNT_MISMATCH", "SOURCE_OBJECT_LIST_COUNT_MISMATCH",
        "OBJECT_RECT_CHANGED", "PARENT_META_ATTACH_FAILED",
    ):
        assert f'"{code}"' in source

    clone = source.split("clone_fullscreen_batch_buffer (GstBuffer *source", 1)[1].split(
        "static gboolean\nfullscreen_target_is_current", 1
    )[0]
    assert "gst_buffer_get_nvds_batch_meta (copy) != copied" in clone
    assert "gst_buffer_peek_memory (copy, i) != gst_buffer_peek_memory (source, i)" in clone
    assert "FULLSCREEN_STAGE_FAIL stage=metadata_isolation" in source
    assert "fullscreen_object_copy_signature_matches" in source
    assert "compare_fullscreen_frame_objects" in source
    assert "matches != 1 || copied_positions_used[copied_position]" in source
    assert "if (original->object_id != copied->object_id)" in source
    for field in (
        "original_object_pos=%u", "copied_object_pos_valid=%s",
        "copied_object_pos=%u", "original_object_id=%",
        "copied_object_id=%", "frame_source_id=%u", "frame_num=%d",
        "batch_id=%u", "selection_generation=%u",
    ):
        assert field in source
    for field in (
        "source_frame_width", "source_frame_height", "pipeline_width",
        "pipeline_height", "buffer_pts", "selection_generation",
        "failed_fields=%s", "original={", "copied={",
    ):
        assert field in source

    take = source.split("take_fullscreen_batch_copy (MosaicPreview *preview", 1)[1].split(
        "static void\nappend_json_string", 1
    )[0]
    assert take.index('"SELECTION_GENERATION_MISMATCH"') < take.index(
        "for (GList *node = preview->fullscreen_batch_copies.head"
    )
    assert '"SELECTED_SOURCE_MISMATCH"' in take
    assert "EXACT_GST_BUFFER_IDENTITY_MISMATCH" in take

    input_probe = source.split("fullscreen_input_probe (GstPad *pad", 1)[1].split(
        "static GstPadProbeReturn\nfullscreen_tiler_input_probe", 1
    )[0]
    assert "distinct_source_count=%u" in input_probe
    assert "absent_batches=%d" in input_probe
    assert "absent_batches % 40 == 0" in input_probe
    assert '"partial_batch_target_absent"' in input_probe
    assert '"full_batch_target_absent"' in input_probe
    assert "selected_source_observed_after_absence" in input_probe
    assert "DUPLICATE_TARGET_FRAME_META" in input_probe


def test_fullscreen_copy_restores_only_deepstream_91_omitted_pipeline_geometry():
    source = (Path(__file__).resolve().parents[1] /
              "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    restore = source.split("restore_copied_pipeline_geometry (", 1)[1].split(
        "static guint\nfullscreen_geometry_mismatch_fields", 1
    )[0]
    assert "copied->pipeline_width = original->pipeline_width" in restore
    assert "copied->pipeline_height = original->pipeline_height" in restore
    assert "source_frame_width" not in restore
    assert "source_frame_height" not in restore

    clone = source.split("clone_fullscreen_batch_buffer (GstBuffer *source", 1)[1].split(
        "static gboolean\nfullscreen_target_is_current", 1
    )[0]
    assert "restore_copied_pipeline_geometry (old, new)" in clone
    assert "fullscreen_geometry_mismatch_fields (old," in clone
    assert "FULLSCREEN_COPY_FRAME_GEOMETRY_CHANGED" in clone


def test_fullscreen_copy_cpu_harness_covers_reordered_ids_and_all_sources():
    harness = (Path(__file__).resolve().parents[1] /
               "tests/fullscreen_batch_copy_contract.c").read_text()
    assert "test_deepstream_object_id_copy_and_list_order" in harness
    assert "for (guint source = 0; source < 6; source++)" in harness
    assert "G_GUINT64_CONSTANT (0x100000001)" in harness
    assert "G_GUINT64_CONSTANT (0x8000000000000001)" in harness
    assert "UNTRACKED_OBJECT_ID" in harness
    assert "copied_pos=%u" in harness
    assert '==, "OBJECT_ID_CHANGED"' in harness
    assert '==, "OBJECT_CORRESPONDENCE_AMBIGUOUS"' in harness
    assert "test_source_generation_snapshot_serialization" in harness
    assert "for (guint64 generation = 0; generation <= 2; generation++)" in harness
    assert "Not serialized while invalid" in harness


def test_fullscreen_snapshot_correlates_post_tracker_and_post_tiler_objects():
    root = Path(__file__).resolve().parents[1]
    branch = (root / "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    wall = (root / "src/ui/camera_wall.py").read_text()
    verifier = (root / "scripts/validate_production_wall.py").read_text()

    assert r'\"object_id\"' in branch and r'\"native_track_id\"' in branch
    assert r'\"detector_confidence\"' in branch and r'\"tracker_confidence\"' in branch
    assert r'\"osd_text\":{\"display_text\"' in branch
    assert "object->text_params.display_text" in branch
    assert "object->text_params.x_offset" in branch
    assert "object->text_params.y_offset" in branch
    assert r'\"detector_bbox_info\"' in branch and r'\"tracker_bbox_info\"' in branch
    assert r'\"rect_params\"' in branch
    assert r'\"bbox_coordinate_space\":\"pipeline\"' in branch
    assert r'\"source_identity_stage\":\"post_tracker_pre_tiler\"' in branch
    assert r'\"identity_correlation\":\"gst_buffer_pts_exact\"' in branch
    assert r'\"selection_generation\":%u' in branch
    assert r'\"snapshot_schema_version\":2' in branch
    assert r'\"source_generation_valid\":%s,\"source_generation\":%s' in branch
    assert 'six_live_preview_frame_generation (' in branch
    assert 'identity->source_generation_valid = source_generation_valid' in branch
    assert r'\"branch_pts_valid\":%s' in branch
    assert r'\"objects\":%s' in branch and r'\"fullscreen_objects\":%s' in branch
    assert r'\"objects\":[]' not in branch

    source_capture = branch.split("queue_fullscreen_identity (MosaicPreview *preview", 1)[1].split(
        "static FullscreenFrameIdentity *\ntake_fullscreen_identity", 1
    )[0]
    assert 'post_tracker_rect_params' in source_capture
    output_capture = branch.split("record_fullscreen_tiler_metadata (MosaicPreview *preview", 1)[1].split(
        "static void\nformat_source_mask", 1
    )[0]
    assert 'post_fullscreen_tiler_pre_osd_rect_params' in output_capture
    assert "fullscreen_selection_generation" in output_capture
    assert "fullscreen_metadata_generation = generation" in output_capture

    assert 'snapshot_bbox_rows(\n            snapshot, "fullscreen_objects"' in wall
    assert '"selection_generation": selection_generation' in wall
    assert '"fullscreen_metadata": self.fullscreen_tiler_metadata' in wall
    assert '"post_tiler_objects_for_presented_pts"' in verifier
    assert '"post_tiler_metadata_correlated"' in verifier
    assert '_fullscreen_metadata_is_correlated(tile, camera_id, latest)' in verifier
    assert 'metadata.get("branch_pts_ns") == latest["pts_ns"]' not in verifier
    assert '"selection_generation": latest["selection_generation"]' in verifier


def test_fullscreen_generation_comes_from_exact_immutable_native_frame_token():
    root = Path(__file__).resolve().parents[1]
    candidate = root / (
        ".runtime/deepstream-fix6-upstream-20261031/sources/apps/"
        "sample_apps/deepstream-app"
    )
    if not (candidate / "six_live_monitor.c").is_file() or not (candidate / "mosaic_preview_branch.c").is_file():
        pytest.skip("Historical native source is not present in a fresh checkout")
    monitor = (candidate / "six_live_monitor.c").read_text()
    branch = (candidate / "mosaic_preview_branch.c").read_text()
    getter = monitor.split(
        "gboolean six_live_preview_frame_generation (", 1
    )[1].split("void six_live_preview_frame (", 1)[0]
    owner = monitor.split(
        "static SourceOwnerResult source_frame_owner (", 1
    )[1].split("gboolean six_live_preview_frame_generation (", 1)[0]
    queue = branch.split(
        "queue_fullscreen_identity (MosaicPreview *preview", 1
    )[1].split("static FullscreenFrameIdentity *\ntake_fullscreen_identity", 1)[0]
    assert "fm->frame_user_meta_list" in owner
    assert "matches != 1" in owner
    assert "token->source_id != fm->source_id" in owner
    assert "source_generation[fm->source_id] == token->generation" in owner
    assert "six_live_preview_frame_generation (" in queue
    assert "identity->source_generation = source_generation" in queue
    assert "identity->source_generation_valid = source_generation_valid" in queue
    assert "source_generation[source_id]" not in queue
    assert "owner.source_pts != frame_meta->buf_pts" in getter
    assert "*generation = owner.generation" in getter
    label_probe = branch.split("fullscreen_label_probe (GstPad *pad", 1)[1].split(
        "static GstPadProbeReturn\nfullscreen_osd_output_probe", 1
    )[0]
    assert label_probe.index("record_fullscreen_tiler_metadata") < label_probe.index(
        "nvds_add_display_meta_to_frame"
    )
    assert "NO_EXACT_POST_TRACKER_FRAME_MATCH" in label_probe


def test_build_preparer_patches_only_new_copy_and_preserves_official_pin(tmp_path):
    source = tmp_path / "official/sources/apps/sample_apps/deepstream-app"
    source.mkdir(parents=True)
    (source / "Makefile").write_text(
        "NVDS_VERSION:=9.1\n" +
        "SRCS+= /opt/nvidia/deepstream/deepstream/sources/libs/nvds_msgapi_common_src/nvds_utils.cpp\n" +
        "PKGS:= gstreamer-1.0 gstreamer-video-1.0 x11 json-glib-1.0\n",
        encoding="utf-8",
    )
    (source / "deepstream_app_main.c").write_text(
        '#include "six_live_monitor.h"\n' +
        _main_init_fixture(), encoding="utf-8",
    )
    (source / "deepstream_app.c").write_text(
        '#include "six_live_monitor.h"\n'
        '    gst_element_set_state (appCtx->pipeline.pipeline, GST_STATE_NULL);\n',
        encoding="utf-8",
    )
    (source / "six_live_monitor.h").write_text("/* fixture */\n", encoding="utf-8")
    live_monitor = _monitor_fixture()
    (source / "six_live_monitor.c").write_text(live_monitor, encoding="utf-8")
    (source / "deepstream_app_main.o").write_bytes(b"must not copy")
    source_root = source.parents[2]
    for relative in ("apps/apps-common", "includes", "src"):
        (source_root / relative).mkdir(parents=True, exist_ok=True)

    output = tmp_path / "prepared"
    app_copy = prepare(source, output)
    assert app_copy != source
    assert '#include "mosaic_preview_branch.h"' in (app_copy / "deepstream_app_main.c").read_text()
    assert "mosaic_preview_attach (appCtx[i])" in (app_copy / "deepstream_app_main.c").read_text()
    app_text = (app_copy / "deepstream_app.c").read_text()
    assert app_text.index("GST_STATE_NULL") < app_text.index("mosaic_preview_stop")
    assert "gstreamer-app-1.0" in (app_copy / "Makefile").read_text()
    assert "nvds_utils.cpp is staged beside the app" in (app_copy / "Makefile").read_text()
    assert (app_copy / "mosaic_preview_branch.c").is_file()
    assert "add_fullscreen_branch" in (app_copy / "mosaic_preview_branch.c").read_text()
    assert "fullscreen-preview-tiler" in (app_copy / "mosaic_preview_branch.c").read_text()
    copied_monitor = (app_copy / "six_live_monitor.c").read_text()
    assert 'g_getenv ("V11_UI_MOSAIC_PREVIEW_ENABLED")' in copied_monitor
    assert '(!mosaic_preview_labels_enabled() && !attach_probe(' in copied_monitor
    assert 'if (!mosaic_preview_labels_enabled () &&' in copied_monitor
    assert 'SIX_LIVE_ATTACH_ERROR stage=display_sink code=NOT_GST_BASE_SINK' in copied_monitor
    assert 'SIX_LIVE_ATTACH_ERROR stage=display_sink code=EGL_SINK_REQUIRED' in copied_monitor
    assert 'SIX_LIVE_ATTACH_ERROR stage=%s element=%s pad=%s code=PROBE_ATTACH_FAILED' in copied_monitor
    assert '"streammux_src"' in copied_monitor and '"pgie_src"' in copied_monitor
    assert '"nvtracker_src"' in copied_monitor and '"osd_sink"' in copied_monitor
    assert 'SIX_INIT_FAILURE stage=six_live_attach code=MONITOR_ATTACH_FAILED' in (
        app_copy / "deepstream_app_main.c"
    ).read_text()
    assert 'SIX_INIT_FAILURE stage=mosaic_preview_attach code=PREVIEW_BRANCH_INIT_FAILED' in (
        app_copy / "deepstream_app_main.c"
    ).read_text()
    assert "cfg->camera_id != i+1" in copied_monitor
    assert "cfg->camera_id != i ||" not in copied_monitor
    assert 'camera_id=CAM-%02u",i+1' in copied_monitor
    assert (source / "six_live_monitor.c").read_text() == live_monitor
    assert not (app_copy / "deepstream_app_main.o").exists()
    assert "mosaic_preview" not in (source / "deepstream_app_main.c").read_text()
    assert (output / "sources/apps/apps-common").is_dir()
    assert not (output / "sources/apps/apps-common").is_symlink()


def test_live_monitor_labels_yield_only_when_mosaic_feature_is_enabled():
    source = _monitor_fixture()
    patched = patch_live_monitor_text(source)
    assert 'g_getenv ("V11_UI_MOSAIC_PREVIEW_ENABLED")' in patched
    assert '(!mosaic_preview_labels_enabled() && !attach_probe(' in patched
    assert "cfg->camera_id != i+1" in patched
    assert "cfg->camera_id != i ||" not in patched
    assert 'camera_id=CAM-%02u",i+1' in patched
    assert 'labels_probe,0)))return FALSE;' in patched
    assert 'if(!enabled)return TRUE;' in patched
    assert 'if (!mosaic_preview_labels_enabled () &&' in patched
    assert 'GST_IS_BASE_SINK (display_sink)' in patched
    assert 'EGL_SINK_REQUIRED' in patched


def test_live_monitor_accepts_patched_source_without_changing_external_ids():
    source = _monitor_fixture()
    patched = patch_live_monitor_text(source)
    assert patched.count("cfg->camera_id != i+1") == 1
    assert "cfg->camera_id != i ||" not in patched
    assert 'camera_id=CAM-%02u",i+1' in patched


def test_mosaic_preview_fakesink_is_accepted_without_weakening_egl_default():
    source = _monitor_fixture()
    patched = patch_live_monitor_text(source)
    mosaic_guard = patched.index("if (!mosaic_preview_labels_enabled () &&")
    egl_factory_check = patched.index('"nveglglessink"', mosaic_guard)
    assert mosaic_guard < egl_factory_check
    assert 'if (!display_sink || !GST_IS_BASE_SINK (display_sink))' in patched
    assert 'SIX_LIVE_ATTACH_ERROR stage=display_sink code=NOT_GST_BASE_SINK' in patched
    assert 'SIX_LIVE_ATTACH_ERROR stage=display_sink code=EGL_SINK_REQUIRED' in patched
    assert 'SIX_LIVE_ATTACH_ERROR stage=%s element=%s pad=%s code=PROBE_ATTACH_FAILED' in patched
    assert '"streammux_src"' in patched and '"pgie_src"' in patched
    assert '"nvtracker_src"' in patched and '"osd_sink"' in patched


def test_main_pipeline_startup_reports_exact_initialization_stage():
    from native.deepstream.prepare_mosaic_viewer_build import patch_app_text

    makefile = (
        "NVDS_VERSION:=9.1\n"
        "SRCS+= /opt/nvidia/deepstream/deepstream/sources/libs/nvds_msgapi_common_src/nvds_utils.cpp\n"
        "PKGS:= gstreamer-1.0 gstreamer-video-1.0 x11 json-glib-1.0\n"
    )
    main, _app, _make = patch_app_text(
        '#include "six_live_monitor.h"\n' + _main_init_fixture(),
        '#include "six_live_monitor.h"\n    gst_element_set_state (appCtx->pipeline.pipeline, GST_STATE_NULL);\n',
        makefile,
    )
    for stage in ("credential_validation", "create_pipeline", "six_live_attach", "mosaic_preview_attach"):
        assert f"SIX_INIT stage={stage}" in main
        assert f"SIX_INIT_FAILURE stage={stage}" in main


def test_build_preparer_refuses_overwrite_and_wrong_deepstream_version(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "deepstream_app_main.c").write_text("", encoding="utf-8")
    makefile = source / "Makefile"
    makefile.write_text("NVDS_VERSION:=9.1\n", encoding="utf-8")
    output = tmp_path / "existing"
    output.mkdir()
    try:
        prepare(source, output)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output must not be overwritten")
    output.rmdir()
    makefile.write_text("NVDS_VERSION:=9.2\n", encoding="utf-8")
    try:
        prepare(source, output)
    except ValueError as exc:
        assert "DeepStream 9.1" in str(exc)
    else:
        raise AssertionError("wrong SDK version must be rejected")


def test_native_branch_maps_zero_based_source_ids_to_one_based_camera_ids():
    root = Path(__file__).resolve().parents[1]
    source = (root / "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    assert 'gst_element_get_static_pad (instance->osd_bin.nvosd, "sink")' in source
    assert '"max-size-buffers", 1u' in source and '"leaky", 2' in source
    assert '"max-buffers", 1u, "drop", TRUE' in source
    assert '"sync", FALSE, "async", FALSE' in source
    assert 'gst_element_link (instance->osd_bin.bin, preview->tee)' in source
    assert 'gst_pad_unlink (preview->osd_src_pad, preview->sink_bin_pad)' in source
    assert 'gst_pad_link (preview->tee_main_pad, preview->sink_bin_pad)' in source
    assert 'gst_element_link_many (preview->queue, preview->converter' in source
    assert 'GST_VIDEO_FORMAT_BGRx' in source
    assert 'GST_CAPS_FEATURE_MEMORY_SYSTEM_MEMORY' in source
    assert '"memory:NVMM"' in source
    assert 'gst_video_frame_map (&frame, &info, buffer, GST_MAP_READ)' in source
    assert 'gst_buffer_get_size (buffer) < GST_VIDEO_INFO_SIZE (&info)' in source
    assert 'end_offset > buffer_size' in source
    assert '#define MOSAIC_HEIGHT 720u' in source
    assert '#define MOSAIC_TILE_WIDTH (MOSAIC_WIDTH / MOSAIC_COLUMNS)' in source
    assert '#define MOSAIC_TILE_HEIGHT (MOSAIC_HEIGHT / MOSAIC_ROWS)' in source
    assert 'camera_id != source_id + 1u' in source
    assert 'camera_id != source_id)' not in source
    assert 'LOCK_EX | LOCK_NB' in source
    assert 'unlink (IPC_LOCK_PATH)' not in source
    assert 'frame_meta->source_id' in source
    probe = source.split('camera_labels_probe (', 1)[1].split('static gboolean\nstats_tick', 1)[0]
    assert probe.count('nvds_add_display_meta_to_frame') == 1
    assert 'display->num_labels = MOSAIC_LABEL_COUNT' in probe
    assert 'G_N_ELEMENTS (camera_labels)' in probe
    assert 'label->display_text = g_strdup (camera_labels[source_id])' in probe
    assert 'nvds_add_display_meta_to_frame (composite_frame_meta, display)' in probe
    assert 'MOSAIC_LABEL_METADATA' in probe and 'frame_meta_count' in probe
    for camera_id in range(1, 7):
        assert f'"CAM-{camera_id:02d}"' in source
    preparer = (root / "native/deepstream/prepare_mosaic_viewer_build.py").read_text()
    assert 'LIVE_CAMERA_ID_CHECK = "cfg->camera_id != i+1"' in preparer
    native_config = (root / "src/detection/live_config.py").read_text()
    assert 'tiled_height = 720 if mosaic_preview else 1080' in native_config
    ipc = (root / "src/ipc/mosaic_preview_ipc_v1.py").read_text()
    assert 'MOSAIC_PREVIEW_PATH = "/dev/shm/ai-surveillance-mosaic-preview/preview-v1.bin"' in ipc
    assert 'CONTAINER_MOSAIC_PREVIEW_PATH = f"{CONTAINER_MOSAIC_PREVIEW_DIR}/preview-v1.bin"' in ipc
    assert '"/run/mosaic-preview/preview-v1.bin"' in source
    launcher = (root / "src/runtime/live_launcher.py").read_text()
    assert 'V11_UI_MOSAIC_PREVIEW_PATH={CONTAINER_MOSAIC_PREVIEW_PATH}' in launcher


def test_ui_reader_is_background_latest_only_and_reports_stale_state():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/ui/mosaic_preview.py").read_text()
    assert "class _MosaicReaderThread(threading.Thread)" in source
    assert "nonblocking_lock=True" in source
    assert "LatestFrameMailbox" in source
    assert "MOSAIC PREVIEW OFFLINE" in source
    assert "MOSAIC PREVIEW STALE" in source
    assert "self._reader.join(timeout=1.0)" in source
    assert "aspect_fit_size(" in source
    assert "Qt.AspectRatioMode.KeepAspectRatio" in source
    native = (root / "native/deepstream/mosaic_preview/mosaic_preview_branch.c").read_text()
    assert "ipc_failures" in native and "queue_overruns" in native
    assert 'copy_latency_p50_ns' in native and 'copy_latency_p95_ns' in native
