#!/usr/bin/env python3
"""Prepare a separate DeepStream 9.1 mosaic-viewer build tree.

This copies the preserved isolated six-live-viewer app source into a new
output directory, then adds the optional post-OSD preview branch. It does not
build, launch Docker, run GPU code, or open a source.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_APP = ROOT / ".runtime/six-live-viewer-20261025-r1/build-src/sources/apps/sample_apps/deepstream-app"
BRANCH_DIR = ROOT / "services/gpu/runtime/mosaic_preview"
PKGS_OLD = "PKGS:= gstreamer-1.0 gstreamer-video-1.0 x11 json-glib-1.0"
PKGS_NEW = "PKGS:= gstreamer-1.0 gstreamer-video-1.0 gstreamer-app-1.0 x11 json-glib-1.0"
NVDS_UTILS_OLD = "SRCS+= /opt/nvidia/deepstream/deepstream/sources/libs/nvds_msgapi_common_src/nvds_utils.cpp"
NVDS_UTILS_NEW = "# nvds_utils.cpp is staged beside the app and selected by the SRCS wildcard"
INIT_BLOCK_OLD = """  for (i = 0; i < num_instances; i++) {
    if (!six_live_prepare (appCtx[i]) || !create_pipeline (appCtx[i], NULL,
            all_bbox_generated, perf_cb, overlay_graphics) || !six_live_attach (appCtx[i])) {
      NVGSTDS_ERR_MSG_V (\"Failed to create pipeline\");
      return_value = -1;
      goto done;
    }
  }
"""
INIT_BLOCK_NEW = """  for (i = 0; i < num_instances; i++) {
    g_print (\"SIX_INIT stage=credential_validation\\n\");
    if (!six_live_prepare (appCtx[i])) {
      g_printerr (\"SIX_INIT_FAILURE stage=credential_validation code=PREPARE_REJECTED\\n\");
      return_value = -1;
      goto done;
    }
    g_print (\"SIX_INIT stage=create_pipeline\\n\");
    if (!create_pipeline (appCtx[i], NULL, all_bbox_generated, perf_cb,
            overlay_graphics)) {
      g_printerr (\"SIX_INIT_FAILURE stage=create_pipeline code=COMPONENT_INIT_FAILED\\n\");
      return_value = -1;
      goto done;
    }
    g_print (\"SIX_INIT stage=six_live_attach\\n\");
    if (!six_live_attach (appCtx[i])) {
      g_printerr (\"SIX_INIT_FAILURE stage=six_live_attach code=MONITOR_ATTACH_FAILED\\n\");
      return_value = -1;
      goto done;
    }
    g_print (\"SIX_INIT stage=mosaic_preview_attach\\n\");
    if (!mosaic_preview_attach (appCtx[i])) {
      g_printerr (\"SIX_INIT_FAILURE stage=mosaic_preview_attach code=PREVIEW_BRANCH_INIT_FAILED\\n\");
      return_value = -1;
      goto done;
    }
  }
"""
NULL_STATE_LINE = "    gst_element_set_state (appCtx->pipeline.pipeline, GST_STATE_NULL);"
LIVE_LABEL_ATTACH_OLD = '!attach_probe(app->pipeline.instance_bins[0].osd_bin.nvosd,"sink",labels_probe,0)'
LIVE_LABEL_ATTACH_NEW = '(!mosaic_preview_labels_enabled() && !attach_probe(app->pipeline.instance_bins[0].osd_bin.nvosd,"sink",labels_probe,0))'
LIVE_CAMERA_ID_CHECK = "cfg->camera_id != i+1"
LIVE_LABEL_HELPER = """static gboolean mosaic_preview_labels_enabled (void)
{
  const gchar *value = g_getenv (\"V11_UI_MOSAIC_PREVIEW_ENABLED\");
  return value && g_strcmp0 (value, \"1\") == 0;
}

"""
LIVE_SINK_CHECK_OLD = """  display_sink=app->pipeline.instance_bins[0].sink_bin.sub_bins[0].sink;
  if(!display_sink || !g_str_has_prefix(G_OBJECT_TYPE_NAME(display_sink),\"GstEgl\")) {
    /* Factory identity is authoritative; type names vary between builds. */
    GstElementFactory *factory=display_sink?gst_element_get_factory(display_sink):NULL;
    if(!factory || g_strcmp0(gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory)),\"nveglglessink\"))return FALSE;
  }
"""
ATTACH_PROBE_OLD = """static gboolean attach_probe (GstElement *element,const gchar *name,GstPadProbeCallback cb,guint stage) {
  if(!element)return FALSE;
  GstPad *pad=gst_element_get_static_pad(element,name);
  if(!pad)return FALSE;
  gulong id=gst_pad_add_probe(pad,GST_PAD_PROBE_TYPE_BUFFER,cb,GUINT_TO_POINTER(stage),NULL);gst_object_unref(pad);return id!=0;
}
"""
ATTACH_PROBE_NEW = """static gboolean attach_probe (GstElement *element,const gchar *name,GstPadProbeCallback cb,guint stage) {
  const gchar *stage_name = stage == 1 ? "streammux_src" :
      stage == 2 ? "pgie_src" : stage == 3 ? "nvtracker_src" : "osd_sink";
  if (!element) {
    g_printerr ("SIX_LIVE_ATTACH_ERROR stage=%s code=ELEMENT_MISSING\\n", stage_name);
    return FALSE;
  }
  GstPad *pad=gst_element_get_static_pad(element,name);
  if (!pad) {
    g_printerr ("SIX_LIVE_ATTACH_ERROR stage=%s element=%s pad=%s code=PAD_MISSING\\n",
        stage_name, GST_ELEMENT_NAME (element), name);
    return FALSE;
  }
  gulong id=gst_pad_add_probe(pad,GST_PAD_PROBE_TYPE_BUFFER,cb,GUINT_TO_POINTER(stage),NULL);
  gst_object_unref(pad);
  if (!id) {
    g_printerr ("SIX_LIVE_ATTACH_ERROR stage=%s element=%s pad=%s code=PROBE_ATTACH_FAILED\\n",
        stage_name, GST_ELEMENT_NAME (element), name);
    return FALSE;
  }
  return TRUE;
}
"""
LIVE_SINK_CHECK_NEW = """  display_sink=app->pipeline.instance_bins[0].sink_bin.sub_bins[0].sink;
  if (!display_sink || !GST_IS_BASE_SINK (display_sink)) {
    g_printerr (\"SIX_LIVE_ATTACH_ERROR stage=display_sink code=NOT_GST_BASE_SINK\\n\");
    return FALSE;
  }
  /* The mosaic path publishes from a separate post-OSD branch and deliberately
   * configures the ordinary sink as fakesink; it does not require EGL/X11. */
  if (!mosaic_preview_labels_enabled () &&
      !g_str_has_prefix (G_OBJECT_TYPE_NAME (display_sink), \"GstEgl\")) {
    GstElementFactory *factory = gst_element_get_factory (display_sink);
    if (!factory || g_strcmp0 (
            gst_plugin_feature_get_name (GST_PLUGIN_FEATURE (factory)),
            \"nveglglessink\")) {
      g_printerr (\"SIX_LIVE_ATTACH_ERROR stage=display_sink code=EGL_SINK_REQUIRED\\n\");
      return FALSE;
    }
  }
"""


def patch_app_text(main_source: str, app_source: str, makefile: str) -> tuple[str, str, str]:
    if main_source.count('#include "six_live_monitor.h"') != 1:
        raise ValueError("isolated DeepStream app source lacks the expected six-live hook")
    if main_source.count(INIT_BLOCK_OLD) != 1:
        raise ValueError("isolated DeepStream app source has an unexpected pipeline startup hook")
    if app_source.count('#include "six_live_monitor.h"') != 1:
        raise ValueError("isolated DeepStream app source lacks the shutdown monitor hook")
    if app_source.count(NULL_STATE_LINE) != 1:
        raise ValueError("isolated DeepStream app source has an unexpected NULL transition")
    if makefile.count(PKGS_OLD) != 1:
        raise ValueError("isolated DeepStream app Makefile differs from the reviewed 9.1 source")
    if makefile.count(NVDS_UTILS_OLD) != 1:
        raise ValueError("isolated DeepStream app Makefile has an unexpected nvds_utils source path")

    main_source = main_source.replace(
        '#include "six_live_monitor.h"',
        '#include "six_live_monitor.h"\n#include "mosaic_preview_branch.h"', 1,
    ).replace(INIT_BLOCK_OLD, INIT_BLOCK_NEW, 1)
    app_source = app_source.replace(
        '#include "six_live_monitor.h"',
        '#include "six_live_monitor.h"\n#include "mosaic_preview_branch.h"', 1,
    ).replace(NULL_STATE_LINE, NULL_STATE_LINE + "\n    mosaic_preview_stop ();", 1)
    makefile = makefile.replace(PKGS_OLD, PKGS_NEW, 1)
    # The NVIDIA Makefile otherwise writes nvds_utils.o into /opt, outside the
    # isolated writable build tree. The build step stages this pinned 9.1 file
    # beside the app and compiles that unchanged source copy instead.
    makefile = makefile.replace(NVDS_UTILS_OLD, NVDS_UTILS_NEW, 1)
    return main_source, app_source, makefile


def patch_live_monitor_text(source: str) -> str:
    """Preserve one-based logical camera IDs and share labels with the mosaic.

    Generated ``camera-id`` values are stable logical IDs 1..6; frame metadata
    and tile positions are indexed 0..5. The monitor validates the logical ID
    and formats labels from the zero-based loop index using ``i + 1``.
    """
    if source.count("gboolean six_live_attach (AppCtx *app) {") != 1:
        raise ValueError("isolated source lacks the expected six-live attach hook")
    guarded_label_count = source.count(LIVE_LABEL_ATTACH_NEW)
    if guarded_label_count not in (0, 1) or (
            guarded_label_count == 0 and source.count(LIVE_LABEL_ATTACH_OLD) != 1):
        raise ValueError("isolated source has an unexpected live-label probe hook")
    if source.count(LIVE_SINK_CHECK_OLD) != 1:
        raise ValueError("isolated source has an unexpected live sink validation")
    if source.count(ATTACH_PROBE_OLD) != 1:
        raise ValueError("isolated source has unexpected live monitor probe helper")
    # Reject missing/ambiguous guards so a future source change does not
    # silently disable the source-to-camera validation.
    if source.count(LIVE_CAMERA_ID_CHECK) != 1:
        raise ValueError("isolated source has an unexpected camera_id validation")
    marker = "gboolean six_live_attach (AppCtx *app) {"
    source = source.replace(marker, LIVE_LABEL_HELPER + marker, 1)
    source = source.replace(ATTACH_PROBE_OLD, ATTACH_PROBE_NEW, 1)
    if not guarded_label_count:
        source = source.replace(LIVE_LABEL_ATTACH_OLD, LIVE_LABEL_ATTACH_NEW, 1)
    return source.replace(LIVE_SINK_CHECK_OLD, LIVE_SINK_CHECK_NEW, 1)


def prepare(source_app: Path, output: Path) -> Path:
    source_app = source_app.resolve(strict=True)
    if not source_app.is_dir() or not (source_app / "deepstream_app_main.c").is_file():
        raise ValueError("source must be the isolated DeepStream 9.1 deepstream-app directory")
    if "NVDS_VERSION:=9.1" not in (source_app / "Makefile").read_text(encoding="utf-8"):
        raise ValueError("source application is not pinned to DeepStream 9.1")
    output = output.resolve()
    if output.exists():
        raise FileExistsError("refusing to overwrite a mosaic build directory")

    app_copy = output / "sources/apps/sample_apps/deepstream-app"
    app_copy.parent.mkdir(parents=True)
    source_ignores = shutil.ignore_patterns("*.o", "deepstream-app")
    shutil.copytree(source_app, app_copy, ignore=source_ignores)

    live_monitor_path = app_copy / "six_live_monitor.c"
    if not live_monitor_path.is_file():
        raise ValueError("isolated DeepStream app is missing six_live_monitor.c")
    live_monitor_path.write_text(
        patch_live_monitor_text(live_monitor_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    source_root = source_app.parents[2]
    for target, source in (
        (output / "sources/apps/apps-common", source_root / "apps/apps-common"),
        (output / "sources/includes", source_root / "includes"),
        (output / "sources/src", source_root / "src"),
    ):
        if not source.exists():
            raise ValueError(f"DeepStream source dependency is missing: {source.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        # The NVIDIA Makefile emits object files next to each source file.
        # Copy these small SDK dependencies into the isolated build tree so
        # compilation never writes into the preserved reference source tree.
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.o"))

    main_path = app_copy / "deepstream_app_main.c"
    app_path = app_copy / "deepstream_app.c"
    make_path = app_copy / "Makefile"
    main, app, makefile = patch_app_text(
        main_path.read_text(encoding="utf-8"),
        app_path.read_text(encoding="utf-8"),
        make_path.read_text(encoding="utf-8"),
    )
    main_path.write_text(main, encoding="utf-8")
    app_path.write_text(app, encoding="utf-8")
    make_path.write_text(makefile, encoding="utf-8")
    shutil.copy2(BRANCH_DIR / "mosaic_preview_branch.c", app_copy / "mosaic_preview_branch.c")
    shutil.copy2(BRANCH_DIR / "mosaic_preview_branch.h", app_copy / "mosaic_preview_branch.h")
    return app_copy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-app-dir", type=Path, default=DEFAULT_SOURCE_APP)
    parser.add_argument("--out", type=Path, required=True,
                        help="new, unused build directory (normally below .runtime)")
    args = parser.parse_args(argv)
    app_copy = prepare(args.source_app_dir, args.out)
    print(f"MOSAIC BUILD TREE READY: {app_copy}")
    print("No compile, container launch, GPU work, or camera access was performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
