"""Automatic tests for gpx_overlay.py."""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

import gpx_overlay as g

DEMO_GPX = ROOT / "examples" / "demo.gpx"
DEMO_FIT = ROOT / "examples" / "demo.fit"
DEMO_TCX = ROOT / "examples" / "demo.tcx"
REAL_FIT = ROOT / "examples" / "2026-09-12-dagersheim-waldlauf.fit"
REFERENCE_FRAME = ROOT / "tests" / "reference_frame.png"


def make_raw_track(count=10, lat0=48.0, lon0=11.0, with_gps=True):
    start = datetime(2026, 1, 1, 9, 0, 0)
    raw = []
    for i in range(count):
        raw.append({
            "time": start + timedelta(seconds=i * 10),
            "lat": lat0 + i * 0.0001 if with_gps else None,
            "lon": lon0 if with_gps else None,
            "ele": 500.0 + i if with_gps else None,
            "hr": 120 + i,
            "cadence": 80,
            "power": 200,
            "temperature": 20.0,
            "distance_m": i * 10.0,
            "speed_mps": 1.0,
        })
    return raw


def make_renderer(data, coords, has_ele, width=320, height=180,
                  graph_metric="elevation", **kwargs):
    font_big = g.load_font(20)
    font_small = g.load_font(10)
    font_medium = g.load_font(14)
    ascent, descent = g.track_totals(data)
    minimap = g.MiniMap(coords, 80, 160, 2) if len(coords) >= 2 else None
    graph = g.ProfileGraph(
        data, metric=graph_metric, width=160, height=60,
        font_small=font_small,
    ) if has_ele else None
    cfg = g.RenderConfig(
        width=width, height=height,
        font_big=font_big, font_small=font_small, font_medium=font_medium,
        has_ele=has_ele, ascent_m=ascent, descent_m=descent,
        **kwargs,
    )
    renderer = g.FrameRenderer(cfg, minimap=minimap, graph=graph)
    renderer.splits = g.compute_splits(data)
    return renderer


def build_reference_frame():
    data, coords, has_ele = g.parse_gpx(str(DEMO_GPX))
    font_big = g.load_font(26)
    font_small = g.load_font(10)
    font_medium = g.load_font(16)
    ascent, descent = g.track_totals(data)
    minimap = g.MiniMap(coords, 160, 160, 2)
    graph = g.ProfileGraph(
        data, width=260, height=90, font_small=font_small,
    )
    cfg = g.RenderConfig(
        width=960, height=540,
        font_big=font_big, font_small=font_small, font_medium=font_medium,
        has_ele=has_ele, min_hr=115, max_hr=155, show_hr_color=True,
        ascent_m=ascent, descent_m=descent, background="transparent",
    )
    renderer = g.FrameRenderer(cfg, minimap=minimap, graph=graph)
    renderer.splits = g.compute_splits(data)
    state = g.interpolate(data, 300.0)
    frame, _ = renderer.render(state, 0.5, 1.0)
    return g.cv2.cvtColor(frame, g.cv2.COLOR_BGRA2RGBA), True


class HelperTests(unittest.TestCase):
    def test_haversine_zero(self):
        self.assertEqual(g.haversine(48.0, 11.0, 48.0, 11.0), 0.0)

    def test_haversine_one_degree_of_latitude(self):
        metres = g.haversine(0.0, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(metres / 1000.0, 111.19, delta=0.2)

    def test_fit_semicircles_to_degrees(self):
        self.assertAlmostEqual(g._fit_semicircles_to_deg(2**31), 180.0)
        self.assertEqual(g._fit_semicircles_to_deg(0), 0.0)
        self.assertIsNone(g._fit_semicircles_to_deg(None))

    def test_format_time(self):
        self.assertEqual(g.fmt_time(0), "00:00")
        self.assertEqual(g.fmt_time(59.9), "00:59")
        self.assertEqual(g.fmt_time(3661), "1:01:01")

    def test_format_pace(self):
        self.assertEqual(g.fmt_pace(None), "--:--")
        self.assertEqual(g.fmt_pace(31), "--:--")
        self.assertEqual(g.fmt_pace(5.5), "5:30")
        self.assertEqual(g.fmt_pace(5.5, "imperial"), "8:51")

    def test_format_speed(self):
        self.assertEqual(g.fmt_speed(None), "--")
        self.assertEqual(g.fmt_speed(12.345), "12.3 km/h")
        self.assertEqual(g.fmt_speed(12.345, "imperial"), "7.7 mph")

    def test_format_distance(self):
        self.assertEqual(g.fmt_distance(4.38), "4.38 km")
        self.assertEqual(g.fmt_distance(4.38, "imperial"), "2.72 mi")

    def test_format_elevation_and_temperature(self):
        self.assertEqual(g.fmt_ele(100.0), "100 m")
        self.assertEqual(g.fmt_ele(100.0, "imperial"), "328 ft")
        self.assertEqual(g.fmt_temp(20.0), "20 °C")
        self.assertEqual(g.fmt_temp(20.0, "imperial"), "68 °F")

    def test_format_slope(self):
        self.assertEqual(g.fmt_slope(None), "--%")
        self.assertEqual(g.fmt_slope(3.21), "+3.2%")
        self.assertEqual(g.fmt_slope(-3.21), "-3.2%")
        self.assertEqual(g.fmt_slope(0.0), "0.0%")

    def test_format_delta(self):
        self.assertEqual(g.fmt_delta(None), "--")
        self.assertEqual(g.fmt_delta(0.1), "0:00")
        self.assertEqual(g.fmt_delta(-45), "-0:45")
        self.assertEqual(g.fmt_delta(45), "+0:45")
        self.assertEqual(g.fmt_delta(3661), "+1:01:01")

    def test_slope_colors_are_unified(self):
        self.assertEqual(g.slope_color(None), g.DEFAULT_ACCENT)
        self.assertEqual(g.slope_color(0.0), (100, 220, 100, 255))
        self.assertEqual(g.slope_color(3.0), (255, 210, 0, 255))
        self.assertEqual(g.slope_color(6.0), (255, 140, 0, 255))
        self.assertEqual(g.slope_color(8.0), (255, 140, 0, 255))
        self.assertEqual(g.slope_color(10.0), (255, 60, 60, 255))

    def test_heart_rate_colors(self):
        self.assertEqual(g.hr_color(None, 100, 191), g.DEFAULT_ACCENT)
        self.assertEqual(g.hr_color(100, 100, 191), (255, 255, 255, 255))
        self.assertEqual(g.hr_color(191, 100, 191), (255, 0, 0, 255))
        self.assertEqual(g.hr_color(150, 100, 100), g.DEFAULT_ACCENT)

    def test_corner_positions(self):
        args = (1000, 800, 100, 50, 40)
        self.assertEqual(g.corner_xy("top-left", *args), (40, 40))
        self.assertEqual(g.corner_xy("top-right", *args), (860, 40))
        self.assertEqual(g.corner_xy("bottom-left", *args), (40, 710))
        self.assertEqual(g.corner_xy("bottom-right", *args), (860, 710))

    def test_spring_easing(self):
        self.assertAlmostEqual(g.ease_out_spring(0.0), 0.0)
        self.assertAlmostEqual(g.ease_out_spring(1.0), 1.0)
        self.assertAlmostEqual(g.ease_out_spring(-1.0), 0.0)
        self.assertAlmostEqual(g.ease_out_spring(2.0), 1.0)
        self.assertGreater(g.ease_out_spring(0.28), 1.0)

    def test_unit_labels(self):
        metric = g.unit_labels("metric")
        imperial = g.unit_labels("imperial")
        self.assertEqual(metric["distance"], "km")
        self.assertEqual(imperial["distance"], "mi")
        self.assertAlmostEqual(imperial["split_km"], g.KM_PER_MILE)

    def test_auto_stat_mode(self):
        self.assertEqual(g._auto_stat_mode("cycling"), "speed")
        self.assertEqual(g._auto_stat_mode("ride"), "speed")
        self.assertEqual(g._auto_stat_mode("e_bike"), "speed")
        self.assertEqual(g._auto_stat_mode("running"), "pace")
        self.assertEqual(g._auto_stat_mode(None), "pace")

    def test_power_default_for_running(self):
        self.assertFalse(g._resolve_power(None, None, "running"))
        self.assertTrue(g._resolve_power(None, None, "cycling"))
        self.assertTrue(g._resolve_power(None, None, None))
        self.assertFalse(g._resolve_power(None, False, "cycling"))
        self.assertTrue(g._resolve_power(None, True, "running"))
        self.assertTrue(g._resolve_power(True, False, "running"))
        self.assertFalse(g._resolve_power(False, True, "cycling"))

    def test_cycling_preset_shows_avg_power(self):
        self.assertTrue(g.PRESETS["cycling"]["avg_power"])
        self.assertFalse(g.PRESETS["running"]["avg_power"])
        self.assertFalse(g.PRESETS["general"]["avg_power"])

    def test_resolve_size(self):
        def args(**kwargs):
            values = {"aspect": "16:9", "width": None, "height": None}
            values.update(kwargs)
            return type("Args", (), values)

        self.assertEqual(g._resolve_size(args()), (1920, 1080))
        self.assertEqual(g._resolve_size(args(aspect="9:16")), (1080, 1920))
        self.assertEqual(g._resolve_size(args(aspect="1:1")), (1080, 1080))
        self.assertEqual(g._resolve_size(args(width=640)), (640, 360))
        self.assertEqual(g._resolve_size(args(height=1080)), (1920, 1080))

    def test_progress_default_is_top(self):
        args = g.build_parser().parse_args(["activity.gpx"])
        self.assertEqual(args.progress_position, "top")

    def test_source_default_is_auto(self):
        args = g.build_parser().parse_args(["activity.gpx"])
        self.assertEqual(args.source, "auto")

    def test_pace_default_is_top_right(self):
        args = g.build_parser().parse_args(["activity.gpx"])
        self.assertEqual(args.pace_position, "top-right")

    def test_cadence_off_by_default(self):
        args = g.build_parser().parse_args(["activity.gpx"])
        self.assertIsNone(args.cadence)
        self.assertFalse(g.PRESETS["general"]["cadence"])
        self.assertFalse(g.PRESETS["running"]["cadence"])
        self.assertFalse(g.PRESETS["cycling"]["cadence"])

    def test_track_totals_keeps_gradual_climb(self):
        data = [{"ele_m": 100.0 + i * 0.1} for i in range(101)]
        ascent, descent = g.track_totals(data)
        self.assertAlmostEqual(ascent, 10.0, delta=1.0)
        self.assertAlmostEqual(descent, 0.0, delta=0.1)

    def test_track_totals_prefers_fit_session_values(self):
        data = [{"ele_m": 100.0}, {"ele_m": 101.0}]
        data[-1]["total_ascent_m"] = 48.0
        data[-1]["total_descent_m"] = 47.0
        self.assertEqual(g.track_totals(data), (48.0, 47.0))

    def test_fit_field_value_case(self):
        class Record:
            def __init__(self, values):
                self.values = values

            def get_value(self, name):
                return self.values.get(name)

        record = Record({"Power": 250})
        self.assertEqual(
            g._fit_field_value(record, "power", "Power", "watts"), 250
        )


class DemoFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpx_data, cls.gpx_coords, cls.gpx_has_ele = g.parse_gpx(
            str(DEMO_GPX)
        )
        cls.fit_data, cls.fit_coords, cls.fit_has_ele = g.parse_gpx(
            str(DEMO_FIT)
        )
        cls.tcx_data, cls.tcx_coords, cls.tcx_has_ele = g.parse_gpx(
            str(DEMO_TCX)
        )

    def test_gpx_demo(self):
        self.assertEqual(len(self.gpx_data), 121)
        self.assertEqual(len(self.gpx_coords), 121)
        self.assertTrue(self.gpx_has_ele)
        self.assertEqual(self.gpx_data[0]["elapsed_s"], 0.0)
        self.assertAlmostEqual(self.gpx_data[-1]["elapsed_s"], 600.0)
        self.assertAlmostEqual(self.gpx_data[-1]["distance_km"], 4.38, delta=0.05)
        self.assertIsNotNone(self.gpx_data[0]["hr"])
        self.assertIsNotNone(self.gpx_data[-1]["slope_pct"])
        self.assertAlmostEqual(self.gpx_data[-1]["moving_s"], 600.0, delta=1.0)
        self.assertEqual(self.gpx_data[-1]["data_source"], "gps")

    def test_fit_demo(self):
        self.assertEqual(len(self.fit_data), 121)
        self.assertEqual(len(self.fit_coords), 121)
        self.assertTrue(self.fit_has_ele)
        self.assertEqual(self.fit_data[0]["elapsed_s"], 0.0)
        self.assertAlmostEqual(self.fit_data[-1]["elapsed_s"], 600.0)
        self.assertAlmostEqual(self.fit_data[-1]["distance_km"], 4.38, delta=0.05)
        self.assertIsNotNone(self.fit_data[0]["hr"])
        self.assertIsNotNone(self.fit_data[-1]["slope_pct"])
        self.assertEqual(self.fit_data[-1]["sport"], "cycling")
        self.assertEqual(self.fit_data[-1]["data_source"], "footpod")

    def test_tcx_demo(self):
        self.assertEqual(len(self.tcx_data), 121)
        self.assertEqual(len(self.tcx_coords), 121)
        self.assertTrue(self.tcx_has_ele)
        self.assertEqual(self.tcx_data[0]["elapsed_s"], 0.0)
        self.assertAlmostEqual(self.tcx_data[-1]["elapsed_s"], 600.0)
        self.assertAlmostEqual(self.tcx_data[-1]["distance_km"], 4.38, delta=0.05)
        self.assertIsNotNone(self.tcx_data[0]["hr"])
        self.assertIsNotNone(self.tcx_data[-1]["slope_pct"])
        self.assertEqual(self.tcx_data[-1]["sport"], "cycling")
        self.assertEqual(self.tcx_data[-1]["data_source"], "footpod")

    def test_demo_files_agree(self):
        self.assertEqual(len(self.gpx_data), len(self.fit_data))
        self.assertEqual(len(self.gpx_data), len(self.tcx_data))
        for gpx_point, fit_point, tcx_point in zip(
            self.gpx_data, self.fit_data, self.tcx_data
        ):
            self.assertAlmostEqual(gpx_point["elapsed_s"], fit_point["elapsed_s"])
            self.assertAlmostEqual(gpx_point["elapsed_s"], tcx_point["elapsed_s"])
            self.assertAlmostEqual(
                gpx_point["distance_km"], fit_point["distance_km"], delta=0.01
            )
            self.assertAlmostEqual(
                gpx_point["distance_km"], tcx_point["distance_km"], delta=0.01
            )

    def test_track_totals(self):
        ascent, descent = g.track_totals(self.gpx_data)
        self.assertAlmostEqual(ascent, 119.3, delta=2.0)
        self.assertAlmostEqual(descent, 144.5, delta=2.0)

    def test_auto_hr_range(self):
        low, high = g.auto_hr_range(self.gpx_data)
        self.assertEqual((low, high), (115, 155))

    def test_interpolate(self):
        first = g.interpolate(self.gpx_data, -1.0)
        last = g.interpolate(self.gpx_data, 700.0)
        middle = g.interpolate(self.gpx_data, 300.0)

        self.assertIs(first, self.gpx_data[0])
        self.assertIs(last, self.gpx_data[-1])
        self.assertAlmostEqual(middle["elapsed_s"], 300.0)
        self.assertGreater(middle["distance_km"], 0.0)
        self.assertLess(middle["distance_km"], self.gpx_data[-1]["distance_km"])

    def test_splits(self):
        splits = g.compute_splits(self.gpx_data)
        self.assertEqual(len(splits), 4)
        self.assertEqual(splits[0].label, "1 km")
        self.assertAlmostEqual(splits[0].elapsed_s, 137.1, delta=1.0)
        for split in splits:
            self.assertGreater(split.split_s, 0)

        imperial = g.compute_splits(self.gpx_data, "imperial")
        self.assertEqual(len(imperial), 2)
        self.assertEqual(imperial[0].label, "1 mi")

    def test_active_split(self):
        splits = g.compute_splits(self.gpx_data)
        first = splits[0]
        self.assertEqual(g.active_split(splits, first.elapsed_s + 1), first)
        self.assertIsNone(g.active_split(splits, first.elapsed_s + 30))


class RealFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.coords, cls.has_ele = g.parse_gpx(str(REAL_FIT))

    def test_activity(self):
        self.assertEqual(len(self.data), 2243)
        self.assertTrue(self.has_ele)
        self.assertEqual(self.data[-1]["sport"], "running")
        self.assertAlmostEqual(self.data[-1]["elapsed_s"], 2242.0, delta=1.0)
        self.assertAlmostEqual(self.data[-1]["distance_km"], 10.28, delta=0.05)
        self.assertAlmostEqual(self.data[-1]["avg_pace_min_km"], 3.635,
                               delta=0.02)
        self.assertEqual(self.data[-1]["data_source"], "footpod")
        self.assertIsNotNone(self.data[-1]["hr"])
        self.assertIsNotNone(self.data[-1]["cadence"])
        self.assertIsNotNone(self.data[-1]["power"])
        self.assertIsNotNone(self.data[-1]["avg_power"])
        self.assertAlmostEqual(self.data[-1]["avg_power"], 405.5, delta=5.0)
        self.assertIsNotNone(self.data[-1]["temperature"])

    def test_elevation_totals(self):
        ascent, descent = g.track_totals(self.data)
        self.assertEqual(ascent, 48.0)
        self.assertEqual(descent, 48.0)

    def test_footpod_distance_and_pace(self):
        data, _, _ = g.parse_gpx(str(REAL_FIT), source="footpod")
        self.assertAlmostEqual(data[-1]["distance_km"], 10.28, delta=0.05)
        self.assertAlmostEqual(data[-1]["avg_pace_min_km"], 3.635, delta=0.02)
        self.assertEqual(data[-1]["data_source"], "footpod")
        expected = data[-1]["moving_s"] / 60.0 / data[-1]["distance_km"]
        self.assertAlmostEqual(data[-1]["avg_pace_min_km"], expected, delta=0.01)

    def test_source_selection(self):
        gps_data, _, _ = g.parse_gpx(str(REAL_FIT), source="gps")
        footpod_data, _, _ = g.parse_gpx(str(REAL_FIT), source="footpod")

        self.assertEqual(self.data[-1]["data_source"], "footpod")
        self.assertEqual(gps_data[-1]["data_source"], "gps")
        self.assertEqual(footpod_data[-1]["data_source"], "footpod")

        self.assertAlmostEqual(self.data[-1]["distance_km"],
                               footpod_data[-1]["distance_km"], delta=0.001)
        self.assertAlmostEqual(gps_data[-1]["distance_km"], 10.10, delta=0.05)
        self.assertLess(footpod_data[-1]["avg_pace_min_km"],
                        gps_data[-1]["avg_pace_min_km"])

    def test_splits(self):
        self.assertEqual(len(g.compute_splits(self.data)), 10)
        self.assertEqual(len(g.compute_splits(self.data, "imperial")), 6)

    def test_render_power_stats(self):
        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            width=640, height=360, background="black",
            show_power=True, show_avg_power=True,
        )
        state = g.interpolate(self.data, 1200.0)
        labels = [line.label for line in renderer._build_stat_lines(state)]
        self.assertIn("POWER", labels)
        self.assertIn("AVG POWER", labels)
        frame, _ = renderer.render(state, 0.5, 1.0)
        self.assertEqual(frame.shape, (360, 640, 3))

    def test_running_power_hidden_by_default(self):
        show_power = g._resolve_power(
            None, g.PRESETS["general"]["power"], "running"
        )
        self.assertFalse(show_power)
        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            width=640, height=360, background="black",
            show_power=show_power, show_avg_power=False,
        )
        state = g.interpolate(self.data, 1200.0)
        labels = [line.label for line in renderer._build_stat_lines(state)]
        self.assertNotIn("POWER", labels)
        self.assertNotIn("AVG POWER", labels)

    def test_cadence_hidden_by_default(self):
        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            width=640, height=360, background="black",
            show_cadence=False,
        )
        state = g.interpolate(self.data, 1200.0)
        labels = [line.label for line in renderer._build_stat_lines(state)]
        self.assertNotIn("CADENCE", labels)

        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            width=640, height=360, background="black",
            show_cadence=True,
        )
        labels = [line.label for line in renderer._build_stat_lines(state)]
        self.assertIn("CADENCE", labels)


class ParsingEdgeCaseTests(unittest.TestCase):
    def test_multi_segment_gpx(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><name>Two segments</name>
    <type>running</type>
    <trkseg>
      <trkpt lat="48.0" lon="11.0"><ele>500</ele><time>2026-01-01T09:00:00Z</time></trkpt>
      <trkpt lat="48.001" lon="11.0"><ele>505</ele><time>2026-01-01T09:00:10Z</time></trkpt>
    </trkseg>
    <trkseg>
      <trkpt lat="48.010" lon="11.0"><ele>510</ele><time>2026-01-01T09:01:00Z</time></trkpt>
      <trkpt lat="48.011" lon="11.0"><ele>515</ele><time>2026-01-01T09:01:10Z</time></trkpt>
    </trkseg>
  </trk>
</gpx>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            data, coords, has_ele = g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(len(data), 4)
        self.assertEqual(len(coords), 4)
        self.assertTrue(has_ele)
        self.assertGreater(data[-1]["distance_km"], 0.0)
        self.assertEqual(data[-1]["sport"], "running")

    def test_outlier_filter(self):
        raw = make_raw_track()
        raw[5]["lat"] = 49.0
        kept = g._filter_outliers(raw)
        self.assertEqual(len(kept), len(raw) - 1)

    def test_footpod_without_gps(self):
        raw = make_raw_track(with_gps=False)
        data, coords, has_ele = g._process_raw_track(raw, source="auto")
        self.assertEqual(len(data), 10)
        self.assertEqual(coords, [])
        self.assertFalse(has_ele)
        self.assertEqual(data[-1]["data_source"], "footpod")
        self.assertAlmostEqual(data[-1]["distance_km"], 0.09)
        self.assertAlmostEqual(data[-1]["moving_s"], 90.0)
        self.assertAlmostEqual(data[-1]["pace_min_km"], 16.67, delta=0.1)
        self.assertEqual(data[-1]["cadence"], 80)
        self.assertEqual(data[-1]["power"], 200)
        self.assertAlmostEqual(data[-1]["temperature"], 20.0)

    def test_moving_time_excludes_stops(self):
        start = datetime(2026, 1, 1, 9, 0, 0)
        raw = [
            {"time": start, "lat": 48.0, "lon": 11.0, "ele": 500.0,
             "hr": 120, "cadence": None, "power": None,
             "temperature": None},
            {"time": start + timedelta(seconds=10), "lat": 48.001,
             "lon": 11.0, "ele": 501.0, "hr": 121, "cadence": None,
             "power": None, "temperature": None},
            {"time": start + timedelta(seconds=60), "lat": 48.001,
             "lon": 11.0, "ele": 501.0, "hr": 110, "cadence": None,
             "power": None, "temperature": None},
            {"time": start + timedelta(seconds=70), "lat": 48.002,
             "lon": 11.0, "ele": 502.0, "hr": 125, "cadence": None,
             "power": None, "temperature": None},
        ]
        data, _, _ = g._process_raw_track(raw)
        self.assertAlmostEqual(data[-1]["elapsed_s"], 70.0)
        self.assertAlmostEqual(data[-1]["moving_s"], 20.0)
        self.assertIsNotNone(data[-1]["avg_pace_min_km"])
        ascent, _ = g.track_totals(data)
        self.assertGreater(ascent, 0.0)

    def test_source_selection(self):
        start = datetime(2026, 1, 1, 9, 0, 0)

        def make_track(with_gps=True, with_footpod=True):
            track = []
            for i in range(10):
                point = {
                    "time": start + timedelta(seconds=i * 10),
                    "lat": 48.0 + i * 0.00009 if with_gps else None,
                    "lon": 11.0 if with_gps else None,
                    "ele": 500.0 if with_gps else None,
                    "hr": 120,
                    "cadence": None,
                    "power": 200,
                    "temperature": None,
                }
                if with_footpod:
                    point["distance_m"] = i * 20.0
                    point["speed_mps"] = 2.0
                track.append(point)
            return track

        auto_data = g._process_raw_track(make_track())[0]
        footpod_data = g._process_raw_track(make_track(), source="footpod")[0]
        gps_data = g._process_raw_track(make_track(), source="gps")[0]

        self.assertEqual(auto_data[-1]["data_source"], "footpod")
        self.assertAlmostEqual(auto_data[-1]["distance_km"], 0.18, delta=0.005)
        self.assertAlmostEqual(auto_data[-1]["avg_pace_min_km"], 8.33, delta=0.1)
        self.assertAlmostEqual(auto_data[-1]["avg_power"], 200.0, delta=1.0)

        self.assertEqual(footpod_data[-1]["data_source"], "footpod")
        self.assertAlmostEqual(auto_data[-1]["distance_km"],
                               footpod_data[-1]["distance_km"], delta=0.001)

        self.assertEqual(gps_data[-1]["data_source"], "gps")
        self.assertAlmostEqual(gps_data[-1]["distance_km"], 0.09, delta=0.005)
        self.assertAlmostEqual(gps_data[-1]["avg_pace_min_km"], 16.67, delta=0.1)

        gps_only = g._process_raw_track(make_track(with_footpod=False))[0]
        self.assertEqual(gps_only[-1]["data_source"], "gps")
        self.assertAlmostEqual(gps_only[-1]["distance_km"], 0.09, delta=0.005)

        footpod_only = g._process_raw_track(make_track(with_gps=False))[0]
        self.assertEqual(footpod_only[-1]["data_source"], "footpod")
        self.assertAlmostEqual(footpod_only[-1]["distance_km"], 0.18, delta=0.005)

        zero_footpod = make_track(with_footpod=False)
        for point in zero_footpod:
            point["distance_m"] = 0.0
            point["speed_mps"] = 0.0
        zero_data = g._process_raw_track(zero_footpod)[0]
        self.assertEqual(zero_data[-1]["data_source"], "gps")
        self.assertAlmostEqual(zero_data[-1]["distance_km"], 0.09, delta=0.005)

        with self.assertRaises(SystemExit):
            g._process_raw_track(make_track(with_footpod=False),
                                 source="footpod")
        with self.assertRaises(SystemExit):
            g._process_raw_track(make_track(with_gps=False), source="gps")

    def test_average_power(self):
        raw = make_raw_track()
        data, _, _ = g._process_raw_track(raw, source="auto")
        self.assertAlmostEqual(data[-1]["avg_power"], 200.0, delta=1.0)
        self.assertIsNotNone(g.interpolate(data, 50.0)["avg_power"])

    def test_gpx_extension_values(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test"
     xmlns="http://www.topografix.com/GPX/1/1"
     xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1">
  <trk><trkseg>
    <trkpt lat="48.0" lon="11.0">
      <ele>500</ele><time>2026-01-01T09:00:00Z</time>
      <extensions>
        <gpxtpx:TrackPointExtension>
          <gpxtpx:hr>140</gpxtpx:hr>
          <gpxtpx:cad>85</gpxtpx:cad>
          <gpxtpx:atemp>21.5</gpxtpx:atemp>
        </gpxtpx:TrackPointExtension>
        <power>250</power>
      </extensions>
    </trkpt>
    <trkpt lat="48.001" lon="11.0">
      <ele>505</ele><time>2026-01-01T09:00:10Z</time>
    </trkpt>
  </trkseg></trk>
</gpx>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            data, _, _ = g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(data[0]["hr"], 140)
        self.assertEqual(data[0]["cadence"], 85)
        self.assertEqual(data[0]["power"], 250)
        self.assertAlmostEqual(data[0]["temperature"], 21.5)

    def test_malformed_gpx(self):
        with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
            f.write("<gpx><this is not valid")
            path = f.name
        try:
            with self.assertRaises(SystemExit):
                g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_tcx_activity(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<TrainingCenterDatabase
    xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2"
    xmlns:ns3="http://www.garmin.com/xmlschemas/ActivityExtension/v2">
  <Activities>
    <Activity Sport="Biking">
      <Id>2026-01-01T09:00:00Z</Id>
      <Lap StartTime="2026-01-01T09:00:00Z">
        <TotalTimeSeconds>20</TotalTimeSeconds>
        <DistanceMeters>10</DistanceMeters>
        <Track>
          <Trackpoint>
            <Time>2026-01-01T09:00:00Z</Time>
            <Position>
              <LatitudeDegrees>48.0000</LatitudeDegrees>
              <LongitudeDegrees>11.0</LongitudeDegrees>
            </Position>
            <AltitudeMeters>500</AltitudeMeters>
            <DistanceMeters>0</DistanceMeters>
            <HeartRateBpm><Value>140</Value></HeartRateBpm>
            <Cadence>85</Cadence>
            <Extensions><ns3:TPX>
              <ns3:Speed>1.0</ns3:Speed>
              <ns3:Watts>250</ns3:Watts>
              <ns3:Temp>21.5</ns3:Temp>
            </ns3:TPX></Extensions>
          </Trackpoint>
          <Trackpoint>
            <Time>2026-01-01T09:00:10Z</Time>
            <Position>
              <LatitudeDegrees>48.0001</LatitudeDegrees>
              <LongitudeDegrees>11.0</LongitudeDegrees>
            </Position>
            <AltitudeMeters>505</AltitudeMeters>
            <DistanceMeters>10</DistanceMeters>
            <HeartRateBpm><Value>141</Value></HeartRateBpm>
            <Cadence>86</Cadence>
            <Extensions><ns3:TPX>
              <ns3:Speed>1.0</ns3:Speed>
              <ns3:Watts>250</ns3:Watts>
              <ns3:Temp>21.5</ns3:Temp>
            </ns3:TPX></Extensions>
          </Trackpoint>
        </Track>
      </Lap>
    </Activity>
  </Activities>
</TrainingCenterDatabase>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".tcx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            data, coords, has_ele = g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

        self.assertEqual(len(data), 2)
        self.assertEqual(len(coords), 2)
        self.assertTrue(has_ele)
        self.assertEqual(data[-1]["sport"], "cycling")
        self.assertEqual(data[-1]["data_source"], "footpod")
        self.assertAlmostEqual(data[-1]["elapsed_s"], 10.0)
        self.assertAlmostEqual(data[-1]["distance_km"], 0.01)
        self.assertEqual(data[-1]["hr"], 141)
        self.assertEqual(data[-1]["cadence"], 86)
        self.assertEqual(data[-1]["power"], 250)
        self.assertAlmostEqual(data[-1]["temperature"], 21.5)
        self.assertAlmostEqual(data[-1]["ele_m"], 502.5)

    def test_tcx_lap_distance_reset(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<TrainingCenterDatabase
    xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2"
    xmlns:ns3="http://www.garmin.com/xmlschemas/ActivityExtension/v2">
  <Activities>
    <Activity Sport="Running">
      <Lap>
        <Track>
          <Trackpoint>
            <Time>2026-01-01T09:00:00Z</Time>
            <DistanceMeters>0</DistanceMeters>
            <Extensions><ns3:TPX>
              <ns3:RunCadence>90</ns3:RunCadence>
            </ns3:TPX></Extensions>
          </Trackpoint>
          <Trackpoint>
            <Time>2026-01-01T09:00:10Z</Time>
            <DistanceMeters>10</DistanceMeters>
          </Trackpoint>
        </Track>
      </Lap>
      <Lap>
        <Track>
          <Trackpoint>
            <Time>2026-01-01T09:00:20Z</Time>
            <DistanceMeters>0</DistanceMeters>
          </Trackpoint>
          <Trackpoint>
            <Time>2026-01-01T09:00:30Z</Time>
            <DistanceMeters>10</DistanceMeters>
          </Trackpoint>
        </Track>
      </Lap>
    </Activity>
  </Activities>
</TrainingCenterDatabase>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".tcx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            data, _, _ = g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

        self.assertEqual(len(data), 4)
        self.assertEqual(data[-1]["sport"], "running")
        self.assertAlmostEqual(data[-1]["distance_km"], 0.02)
        self.assertAlmostEqual(data[-1]["elapsed_s"], 30.0)
        self.assertEqual(data[0]["cadence"], 90)

    def test_tcx_without_activity_sport(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<TrainingCenterDatabase
    xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2">
  <Courses><Course><Track>
    <Trackpoint>
      <Time>2026-01-01T09:00:00Z</Time>
      <Position>
        <LatitudeDegrees>48.0</LatitudeDegrees>
        <LongitudeDegrees>11.0</LongitudeDegrees>
      </Position>
    </Trackpoint>
    <Trackpoint>
      <Time>2026-01-01T09:00:10Z</Time>
      <Position>
        <LatitudeDegrees>48.0001</LatitudeDegrees>
        <LongitudeDegrees>11.0</LongitudeDegrees>
      </Position>
    </Trackpoint>
  </Track></Course></Courses>
</TrainingCenterDatabase>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".tcx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            data, coords, has_ele = g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

        self.assertEqual(len(data), 2)
        self.assertEqual(len(coords), 2)
        self.assertFalse(has_ele)
        self.assertIsNone(data[-1].get("sport"))
        self.assertEqual(data[-1]["data_source"], "gps")

    def test_malformed_tcx(self):
        with tempfile.NamedTemporaryFile("w", suffix=".tcx", delete=False) as f:
            f.write("<TrainingCenterDatabase><this is not valid")
            path = f.name
        try:
            with self.assertRaises(SystemExit):
                g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_tcx_too_few_points(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<TrainingCenterDatabase
    xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2">
  <Activities><Activity Sport="Running"><Lap><Track>
    <Trackpoint>
      <Time>2026-01-01T09:00:00Z</Time>
      <DistanceMeters>0</DistanceMeters>
    </Trackpoint>
  </Track></Lap></Activity></Activities>
</TrainingCenterDatabase>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".tcx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            with self.assertRaises(SystemExit):
                g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_too_few_points(self):
        content = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><trkseg>
    <trkpt lat="48.0" lon="11.0"><time>2026-01-01T09:00:00Z</time></trkpt>
  </trkseg></trk>
</gpx>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".gpx", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            with self.assertRaises(SystemExit):
                g.parse_gpx(path)
        finally:
            Path(path).unlink(missing_ok=True)


class CompareTests(unittest.TestCase):
    def test_elapsed_at_distance(self):
        data = [
            {"distance_km": 0.0, "elapsed_s": 0.0},
            {"distance_km": 1.0, "elapsed_s": 300.0},
            {"distance_km": 2.0, "elapsed_s": 600.0},
        ]
        compare = g.CompareTrack(data)
        self.assertEqual(compare.elapsed_at(0.5), 150.0)
        self.assertEqual(compare.elapsed_at(1.5), 450.0)
        self.assertIsNone(compare.elapsed_at(3.0))
        self.assertEqual(compare.delta(1.0, 290.0), -10.0)

    def test_elapsed_at_distance_from_track(self):
        data, _, _ = g.parse_gpx(str(DEMO_GPX))
        self.assertAlmostEqual(
            g.elapsed_at_distance(data, 1.0), 137.1, delta=1.0
        )
        self.assertIsNone(g.elapsed_at_distance(data, 100.0))


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.coords, cls.has_ele = g.parse_gpx(str(DEMO_GPX))
        cls.font_small = g.load_font(10)

    def test_minimap_render_and_cache(self):
        minimap = g.MiniMap(self.coords, 80, 160, 2)
        image = minimap.render(0.0)
        self.assertEqual(image.size, (80, 80))
        self.assertIs(image, minimap.render(0.0))
        self.assertEqual(minimap.render(1.0).size, (80, 80))

    def test_minimap_seek_backwards(self):
        minimap = g.MiniMap(self.coords, 80, 160, 2)
        minimap.render(1.0)
        self.assertEqual(minimap.render(0.0).size, (80, 80))
        self.assertEqual(minimap.render(0.5).size, (80, 80))

    def test_profile_graph_modes(self):
        for metric in ("elevation", "speed", "pace", "hr"):
            graph = g.ProfileGraph(
                self.data, metric=metric, width=160, height=60,
                font_small=self.font_small,
            )
            image = graph.render(0.5)
            self.assertEqual(image.size, (160, 60))
            self.assertIs(image, graph.render(0.5))

    def test_profile_graph_seek_backwards(self):
        graph = g.ProfileGraph(
            self.data, width=160, height=60, font_small=self.font_small
        )
        graph.render(1.0)
        self.assertEqual(graph.render(0.0).size, (160, 60))

    def test_elevation_graph_current_gain(self):
        data = []
        for i in range(21):
            data.append({
                "distance_km": i * 0.1,
                "ele_m": 100.0 + i * 0.1,
                "slope_pct": 1.0,
            })

        graph = g.ProfileGraph(
            data, metric="elevation", width=480, height=160,
            font_small=None,
        )
        self.assertAlmostEqual(graph._gain_prefix[0], 0.0)
        self.assertAlmostEqual(graph._gain_prefix[10], 1.0, delta=0.01)
        self.assertAlmostEqual(graph._gain_prefix[-1], 2.0, delta=0.01)

        imperial = g.ProfileGraph(
            data, metric="elevation", width=480, height=160,
            font_small=None, units="imperial",
        )
        self.assertAlmostEqual(imperial._gain_prefix[10], 3.28084, delta=0.01)

        rolling = [
            {"distance_km": 0.0, "ele_m": 100.0, "slope_pct": 0.0},
            {"distance_km": 0.1, "ele_m": 110.0, "slope_pct": 10.0},
            {"distance_km": 0.2, "ele_m": 105.0, "slope_pct": -5.0},
            {"distance_km": 0.3, "ele_m": 108.0, "slope_pct": 3.0},
        ]
        graph = g.ProfileGraph(
            rolling, metric="elevation", width=480, height=160,
            font_small=None,
        )
        self.assertAlmostEqual(graph._gain_prefix[-1], 13.0, delta=0.01)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.coords, cls.has_ele = g.parse_gpx(str(DEMO_GPX))
        cls.state = g.interpolate(cls.data, 300.0)

    def render(self, **kwargs):
        renderer = make_renderer(
            self.data, self.coords, self.has_ele, **kwargs
        )
        return renderer.render(self.state, 0.5, 1.0)

    def test_render_frame_with_alpha(self):
        frame, has_alpha = self.render(background="transparent")
        self.assertTrue(has_alpha)
        self.assertEqual(frame.shape, (180, 320, 4))
        self.assertGreater(int(frame[:, :, 3].max()), 0)

    def test_render_frame_without_alpha(self):
        frame, has_alpha = self.render(background="black")
        self.assertFalse(has_alpha)
        self.assertEqual(frame.shape, (180, 320, 3))

    def test_progress_bar_edges(self):
        accent = (2, 82, 252, 255)    # DEFAULT_ACCENT in BGRA
        track = (200, 200, 200, 255)
        checks = {
            "top": ((5, 1), (315, 1)),
            "bottom": ((5, 178), (315, 178)),
            "left": ((1, 5), (1, 175)),
            "right": ((318, 5), (318, 175)),
        }
        for position, (done_xy, track_xy) in checks.items():
            renderer = make_renderer(
                self.data, self.coords, self.has_ele,
                background="transparent", progress_pos=position,
            )
            frame, _ = renderer.render(self.state, 0.5, 1.0)
            done_x, done_y = done_xy
            track_x, track_y = track_xy
            self.assertEqual(tuple(frame[done_y, done_x]), accent,
                             f"done part not at {position}")
            self.assertEqual(tuple(frame[track_y, track_x]), track,
                             f"track part not at {position}")

    def test_render_imperial_speed_mode(self):
        frame, _ = self.render(
            background="black", units="imperial", show_speed=True,
            show_moving_time=True,
        )
        self.assertEqual(frame.shape, (180, 320, 3))

    def test_render_with_compare(self):
        compare_data, _, _ = g.parse_gpx(str(DEMO_FIT))
        frame, _ = self.render(
            background="transparent", compare=g.CompareTrack(compare_data)
        )
        self.assertEqual(frame.shape, (180, 320, 4))

    def test_render_with_cadence_and_power(self):
        raw = make_raw_track()
        data, coords, has_ele = g._process_raw_track(raw, source="auto")
        renderer = make_renderer(
            data, coords, has_ele, background="black",
            show_cadence=True, show_power=True, show_temperature=True,
        )
        frame, _ = renderer.render(g.interpolate(data, 50.0), 0.5, 1.0)
        self.assertEqual(frame.shape, (180, 320, 3))

    def test_elevation_totals_in_stats_when_graph_is_not_elevation(self):
        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            graph_metric="speed", show_elevation_stats=True,
        )
        labels = [line.label for line in renderer._build_stat_lines(self.state)]
        self.assertIn("ELEV", labels)

        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            graph_metric="elevation", show_elevation_stats=True,
        )
        labels = [line.label for line in renderer._build_stat_lines(self.state)]
        self.assertNotIn("ELEV", labels)

    def test_pace_block_default_top_right(self):
        renderer = make_renderer(self.data, self.coords, self.has_ele)
        renderer.render(self.state, 0.5, 1.0)
        px, py, pw, ph = renderer._pace_rect
        self.assertEqual(py, 40)
        self.assertEqual(px + pw, 320 - 40)

    def test_pace_block_position_option(self):
        renderer = make_renderer(
            self.data, self.coords, self.has_ele,
            pace_pos="bottom-left",
        )
        renderer.render(self.state, 0.5, 1.0)
        px, py, pw, ph = renderer._pace_rect
        self.assertEqual(px, 40)
        self.assertEqual(py + ph, 180 - 40)

    def test_render_matches_reference(self):
        dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        if not dejavu.exists():
            self.skipTest("DejaVu Sans Bold is needed for the reference image")
        self.assertTrue(REFERENCE_FRAME.exists(),
                        "missing tests/reference_frame.png")
        frame, _ = build_reference_frame()
        actual = np.asarray(Image.fromarray(frame).convert("RGBA"))
        expected = np.asarray(Image.open(REFERENCE_FRAME).convert("RGBA"))
        self.assertEqual(actual.shape, expected.shape)

        actual_small = np.asarray(
            Image.fromarray(actual).resize((160, 90), Image.BILINEAR),
            dtype=int,
        )
        expected_small = np.asarray(
            Image.fromarray(expected).resize((160, 90), Image.BILINEAR),
            dtype=int,
        )
        diff = np.abs(actual_small - expected_small)
        self.assertLess(float(diff.mean()), 6.0)
        self.assertLess(float((diff.max(axis=2) > 32).mean()), 0.08)


if __name__ == "__main__":
    unittest.main()
