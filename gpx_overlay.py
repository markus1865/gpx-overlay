#!/usr/bin/env python3
"""
GPX Overlay Video Generator
---------------------------
Makes a video overlay from a GPX, FIT, or TCX activity file. The overlay shows
live activity statistics, a mini-map, and a profile graph.

The script reads GPX, FIT, and TCX files. It writes an H.264 MP4 by default. It can
also write H.265/HEVC MP4, VP9 WebM, and ProRes 4444 MOV files. Use a
transparent background to get an alpha channel.

Dependencies:
    pip install gpxpy pillow numpy opencv-python-headless
    pip install fitparse          # for .fit support

FFmpeg with libx264 is required. Other codecs need libx265, libvpx-vp9, or
prores_ks.

Usage:
    python gpx_overlay.py your_activity.gpx [options]
    python gpx_overlay.py your_activity.fit [options]
    python gpx_overlay.py your_activity.tcx [options]
    python gpx_overlay.py ride.gpx --stat-mode speed

The output file name is the input file name with a .mp4 ending
(your_activity.gpx -> your_activity.mp4). Use --output to set another path.

Use --preview to write one PNG frame. This is the fast way to tune the layout.

Options:
    FILE             Path to the GPX, FIT, or TCX file (required)
    --output         Output filename (default: input name with codec ending)
    --codec          {h264,hevc,webm} Video codec (default: h264; hevc for alpha)
    --preset         {general,running,cycling} Defaults for the activity type
    --aspect         {16:9,9:16,1:1} Canvas preset (default: 16:9)
    --width          Video width in pixels
    --height         Video height in pixels
    --fps            Frames per second             (default: 30)
    --clip-length    Render only the first N seconds of the output video
    --speed          Playback speed multiplier      (default: 1.0)
    --preview        Write one PNG frame at this activity time (s)
    --preview-out    Preview PNG path
    --source         {auto,footpod,gps}  Data source (default: auto)
                                     Auto uses footpod data first, then GPS.
    --stat-mode      {pace,speed}   Show pace (min/km) or speed (km/h)
    --units          {metric,imperial} Units for text and graph (default: metric)
    --bg-alpha       Background box opacity 0-255  (default: 160)
    --position       Stats box corner              (default: top-left)
    --pace-position  Pace/avg pace corner          (default: top-right)
    --map-position   Mini-map corner               (default: bottom-right)
    --map-size       Mini-map side length (px)
    --no-map         Disable the mini-map
    --no-avg-pace    Disable the average pace/speed stat
    --avg-pace-transition {slide,fade}  AVG PACE / AVG SPEED entrance effect
    --no-slope       Disable the slope / gradient display
    --graph          {elevation,speed,pace,hr} Profile graph metric
    --no-graph       Disable the profile graph panel
    --graph-position Corner for the graph          (default: bottom-left)
    --graph-width    Graph width in pixels
    --graph-height   Graph height in pixels
    --no-elevation-stats  Hide total ascent and descent in the graph
    --hr-color       Colour the HR value by intensity
    --min-hr         Min heart rate for HR colour scaling
    --max-hr         Max heart rate for HR colour scaling
    --cadence        Show cadence if the file contains it
                         Off by default.
    --power          Show current power if the file contains it
                         Running hides it by default.
    --avg-power      Show average power if the file contains it
    --temperature    Show temperature if the file contains it
    --moving-time    Show moving time
    --splits         Show a banner at each km or mile
    --progress-bar   Show a progress bar
    --progress-position {top,bottom,left,right}  Progress bar edge (default: top)
    --compare        Second activity file for a time delta at the same distance
    --font           Path to a TrueType font file
    --accent-color   Accent colour as R,G,B
    --text-color     Stat text colour as R,G,B
    --font-size      Base font size (px)
    --outline-width  Text outline thickness (px)
    --background     {transparent,greenscreen,green,grey,gray,
                      black,white,blue}

Corner choices: top-left | top-right | bottom-left | bottom-right

Combine with source footage:
    ffmpeg -i source_video.mp4 -i overlay.mp4 \\
           -filter_complex "[0:v][1:v]overlay=0:0" \\
           -c:v libx264 -crf 18 final_output.mp4
"""

from __future__ import annotations

import argparse
import bisect
import math
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

__version__ = "0.3.0"

try:
    import gpxpy
    import gpxpy.gpx
except ImportError:
    sys.exit("❌  Missing dependency: pip install gpxpy")

try:
    import fitparse
except ImportError:
    fitparse = None

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("❌  Missing dependency: pip install pillow numpy")

try:
    import cv2
except ImportError:
    sys.exit("❌  Missing dependency: pip install opencv-python-headless")


# ============================================================
# Constants
# ============================================================

EARTH_RADIUS_M = 6_371_000
KM_PER_MILE = 1.609344
MOVING_SPEED_MPS = 0.5          # 1.8 km/h
GPS_MAX_SPEED_MPS = 40.0        # 144 km/h
ELE_GAIN_THRESHOLD_M = 1.0
SPLIT_BANNER_S = 5.0

PADDING = 20
LINE_SPACING = 1.25
AVG_PACE_TRANSITION_S = 0.8
MARGIN = 40

DEFAULT_ACCENT = (252, 82, 2, 255)      # Strava orange
DEFAULT_TEXT = (255, 255, 255, 255)
OUTLINE_COLOR = (0, 0, 0, 255)

ALL_CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
ASPECTS = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
}
PRESETS = {
    "general": {
        "stat_mode": None,
        "hr_color": False,
        "cadence": False,
        "power": None,
        "avg_power": False,
        "temperature": False,
    },
    "running": {
        "stat_mode": "pace",
        "hr_color": True,
        "cadence": False,
        "power": False,
        "avg_power": False,
        "temperature": False,
    },
    "cycling": {
        "stat_mode": "speed",
        "hr_color": True,
        "cadence": False,
        "power": True,
        "avg_power": True,
        "temperature": False,
    },
}
CODEC_ENCODERS = {
    "h264": "libx264",
    "hevc": "libx265",
    "webm": "libvpx-vp9",
}
GRAPH_KEYS = {
    "elevation": "ele_m",
    "speed": "speed_kmh",
    "pace": "pace_min_km",
    "hr": "hr",
}


# ============================================================
# Units and formatting
# ============================================================

def unit_labels(units: str) -> dict:
    if units == "imperial":
        return {
            "distance": "mi",
            "speed": "mph",
            "pace": "/mi",
            "elevation": "ft",
            "temperature": "°F",
            "split_km": KM_PER_MILE,
        }
    return {
        "distance": "km",
        "speed": "km/h",
        "pace": "/km",
        "elevation": "m",
        "temperature": "°C",
        "split_km": 1.0,
    }


def dist_to_units(km: float, units: str) -> float:
    return km / KM_PER_MILE if units == "imperial" else km


def speed_to_units(speed_kmh: float, units: str) -> float:
    return speed_kmh / KM_PER_MILE if units == "imperial" else speed_kmh


def pace_to_units(pace_min_km: float, units: str) -> float:
    return pace_min_km * KM_PER_MILE if units == "imperial" else pace_min_km


def ele_to_units(metres: float, units: str) -> float:
    return metres / 0.3048 if units == "imperial" else metres


def fmt_distance(km: float, units: str = "metric") -> str:
    value = dist_to_units(km, units)
    return f"{value:.2f} {'mi' if units == 'imperial' else 'km'}"


def fmt_speed(speed_kmh, units: str = "metric") -> str:
    if speed_kmh is None:
        return "--"
    if units == "imperial":
        return f"{speed_kmh / KM_PER_MILE:.1f} mph"
    return f"{speed_kmh:.1f} km/h"


def _fmt_minutes(value) -> str:
    if value is None or value <= 0:
        return "--:--"
    m = int(value)
    s = int(round((value - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}"


def fmt_pace(pace_min_km, units: str = "metric") -> str:
    if pace_min_km is None:
        return "--:--"
    pace = pace_to_units(pace_min_km, units)
    max_pace = 30.0 * (KM_PER_MILE if units == "imperial" else 1.0)
    if pace > max_pace:
        return "--:--"
    return _fmt_minutes(pace)


def fmt_ele(metres, units: str = "metric", with_unit: bool = True) -> str:
    if metres is None:
        return "--"
    value = ele_to_units(metres, units)
    if not with_unit:
        return f"{value:.0f}"
    return f"{value:.0f} {'ft' if units == 'imperial' else 'm'}"


def fmt_gain(metres, units: str = "metric") -> str:
    return fmt_ele(metres, units)


def fmt_temp(celsius, units: str = "metric") -> str:
    if celsius is None:
        return "--"
    if units == "imperial":
        return f"{celsius * 9.0 / 5.0 + 32.0:.0f} °F"
    return f"{celsius:.0f} °C"


def fmt_time(seconds) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def fmt_slope(slope_pct) -> str:
    if slope_pct is None:
        return "--%"
    sign = "+" if slope_pct > 0 else ""
    return f"{sign}{slope_pct:.1f}%"


def fmt_delta(seconds) -> str:
    if seconds is None:
        return "--"
    if abs(seconds) < 0.5:
        return "0:00"
    sign = "-" if seconds < 0 else "+"
    s = int(round(abs(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{sign}{h}:{m:02d}:{sec:02d}"
    return f"{sign}{m}:{sec:02d}"


# ============================================================
# GPX, FIT, and TCX parsing
# ============================================================

def haversine(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2)
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _local_tag(elem) -> str:
    tag = elem.tag
    return tag.split("}")[-1] if "}" in tag else tag


def _parse_number(text, cast):
    try:
        return cast(text)
    except (TypeError, ValueError):
        return None


def _extract_extension_values(pt) -> dict:
    """Read heart rate, cadence, power, and temperature from GPX extensions."""
    values = {"hr": None, "cadence": None, "power": None, "temperature": None}
    if not pt.extensions:
        return values

    def walk(elem):
        tag = _local_tag(elem).lower()
        text = (elem.text or "").strip()
        if text:
            if tag in ("hr", "heartrate") and values["hr"] is None:
                values["hr"] = _parse_number(text, int)
            elif tag in ("cad", "cadence") and values["cadence"] is None:
                values["cadence"] = _parse_number(text, int)
            elif tag in ("power", "watts") and values["power"] is None:
                values["power"] = _parse_number(text, int)
            elif tag in ("atemp", "temp", "temperature") and values["temperature"] is None:
                values["temperature"] = _parse_number(text, float)
        for child in elem:
            walk(child)

    for ext in pt.extensions:
        walk(ext)
    return values


def _extract_hr(pt):
    return _extract_extension_values(pt)["hr"]


def _fit_semicircles_to_deg(value):
    try:
        return float(value) * (180.0 / 2**31)
    except Exception:
        return None


def _fit_field_value(record, *field_names):
    for name in field_names:
        value = record.get_value(name)
        if value is not None:
            return value
    return None


def _tcx_child(elem, name):
    for child in elem:
        if _local_tag(child) == name:
            return child
    return None


def _tcx_text(elem, name):
    child = _tcx_child(elem, name)
    if child is None or child.text is None:
        return None
    text = child.text.strip()
    return text or None


def _tcx_number(elem, name, cast):
    return _parse_number(_tcx_text(elem, name), cast)


def _tcx_time(text):
    if not text:
        return None
    value = text.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _tcx_extension_values(tp) -> dict:
    """Read speed, power, cadence, and temperature from TCX extensions."""
    values = {
        "speed_mps": None,
        "power": None,
        "cadence": None,
        "temperature": None,
    }
    for elem in tp.iter():
        tag = _local_tag(elem).lower()
        text = (elem.text or "").strip()
        if not text:
            continue
        if tag == "speed" and values["speed_mps"] is None:
            values["speed_mps"] = _parse_number(text, float)
        elif tag in ("watts", "power") and values["power"] is None:
            values["power"] = _parse_number(text, int)
        elif tag in ("runcadence", "cadence") and values["cadence"] is None:
            values["cadence"] = _parse_number(text, int)
        elif tag in ("temp", "temperature") and values["temperature"] is None:
            values["temperature"] = _parse_number(text, float)
    return values


def parse_fit(path: str, source: str = "auto"):
    if fitparse is None:
        sys.exit("❌  Missing dependency: pip install fitparse")

    try:
        fitfile = fitparse.FitFile(path)
        raw = []
        for record in fitfile.get_messages("record"):
            time = record.get_value("timestamp")
            if time is None:
                continue
            lat = record.get_value("position_lat")
            lon = record.get_value("position_long")
            ele = record.get_value("enhanced_altitude")
            if ele is None:
                ele = record.get_value("altitude")
            raw.append({
                "time": time,
                "lat": _fit_semicircles_to_deg(lat) if lat is not None else None,
                "lon": _fit_semicircles_to_deg(lon) if lon is not None else None,
                "ele": ele,
                "hr": record.get_value("heart_rate"),
                "cadence": record.get_value("cadence"),
                "power": _fit_field_value(record, "power", "Power", "watts"),
                "temperature": record.get_value("temperature"),
                "distance_m": _fit_field_value(record, "distance", "total_distance"),
                "speed_mps": _fit_field_value(record, "enhanced_speed", "speed"),
            })
    except Exception as exc:
        sys.exit(f"❌  Cannot read FIT file {path}: {exc}")

    if len(raw) < 2:
        sys.exit("❌  FIT file has fewer than 2 timed records.")

    result, coords, has_ele = _process_raw_track(raw, source=source)

    sport = None
    total_ascent = None
    total_descent = None
    try:
        for session in fitfile.get_messages("session"):
            value = session.get_value("sport")
            if value and sport is None:
                sport = str(value).lower()
            if total_ascent is None:
                total_ascent = session.get_value("total_ascent")
            if total_descent is None:
                total_descent = session.get_value("total_descent")
    except Exception:
        pass
    if sport:
        result[-1]["sport"] = sport
    if total_ascent is not None:
        result[-1]["total_ascent_m"] = float(total_ascent)
    if total_descent is not None:
        result[-1]["total_descent_m"] = float(total_descent)

    return result, coords, has_ele


def parse_tcx(path: str, source: str = "auto"):
    """Read a TCX file.

    Read Garmin Training Center XML files, including activity and course
    files. Trackpoint DistanceMeters is cumulative. A decrease starts a new
    lap or activity, so the parser adds the previous total.
    """
    try:
        tree = ET.parse(path)
    except OSError as exc:
        sys.exit(f"❌  Cannot read {path}: {exc}")
    except ET.ParseError as exc:
        sys.exit(f"❌  Cannot parse TCX file {path}: {exc}")

    root = tree.getroot()

    sport = None
    for activity in root.iter():
        if _local_tag(activity) != "Activity":
            continue
        value = (activity.get("Sport") or "").strip().lower()
        if value:
            sport = value
            break
    if sport in ("biking", "bike", "cycle"):
        sport = "cycling"

    raw = []
    distance_offset = 0.0
    last_distance = None
    for tp in root.iter():
        if _local_tag(tp) != "Trackpoint":
            continue
        time = _tcx_time(_tcx_text(tp, "Time"))
        if time is None:
            continue

        position = _tcx_child(tp, "Position")
        lat = lon = None
        if position is not None:
            lat = _tcx_number(position, "LatitudeDegrees", float)
            lon = _tcx_number(position, "LongitudeDegrees", float)

        hr_elem = _tcx_child(tp, "HeartRateBpm")
        hr = (_tcx_number(hr_elem, "Value", int)
              if hr_elem is not None else None)

        ext = _tcx_extension_values(tp)
        cadence = _tcx_number(tp, "Cadence", int)
        if cadence is None:
            cadence = ext["cadence"]

        distance = _tcx_number(tp, "DistanceMeters", float)
        if distance is not None:
            if last_distance is not None and distance < last_distance - 1.0:
                distance_offset += last_distance
            last_distance = distance
            distance += distance_offset

        raw.append({
            "time": time,
            "lat": lat,
            "lon": lon,
            "ele": _tcx_number(tp, "AltitudeMeters", float),
            "hr": hr,
            "cadence": cadence,
            "power": ext["power"],
            "temperature": ext["temperature"],
            "distance_m": distance,
            "speed_mps": ext["speed_mps"],
        })

    if len(raw) < 2:
        sys.exit("❌  TCX file has fewer than 2 timed track points.")

    result, coords, has_ele = _process_raw_track(raw, source=source)
    if sport:
        result[-1]["sport"] = sport
    return result, coords, has_ele


def parse_gpx(path: str, source: str = "auto"):
    """Read a GPX, FIT, or TCX file.

    The source argument is "auto", "footpod", or "gps". Auto uses footpod
    data when present, then GPS. A forced source exits if its data is
    missing.

    Returns:
        data    List of dicts with elapsed_s, distance_km, pace_min_km,
                avg_pace_min_km, speed_kmh, avg_speed_kmh, hr, cadence,
                power, avg_power, temperature, slope_pct, ele_m, moving_s,
                lat, lon. The last dict also has data_source: footpod or gps.
        coords  List of (lat, lon) for points that have a GPS position.
        has_ele True if the file has elevation data.
    """
    path_obj = Path(path)
    suffix = path_obj.suffix.lower()
    if suffix == ".fit":
        return parse_fit(path, source=source)
    if suffix == ".tcx":
        return parse_tcx(path, source=source)

    try:
        with open(path, "r", encoding="utf-8") as f:
            gpx = gpxpy.parse(f)
    except OSError as exc:
        sys.exit(f"❌  Cannot read {path}: {exc}")
    except Exception as exc:
        sys.exit(f"❌  Cannot parse GPX file {path}: {exc}")

    raw = []
    for track in gpx.tracks:
        for segment in track.segments:
            for pt in segment.points:
                if pt.time is None:
                    continue
                values = _extract_extension_values(pt)
                raw.append({
                    "time": pt.time,
                    "lat": pt.latitude,
                    "lon": pt.longitude,
                    "ele": pt.elevation,
                    "hr": values["hr"],
                    "cadence": values["cadence"],
                    "power": values["power"],
                    "temperature": values["temperature"],
                })

    if len(raw) < 2:
        sys.exit("❌  GPX file has fewer than 2 timed track points.")

    result, coords, has_ele = _process_raw_track(raw, source=source)

    sport = None
    for track in gpx.tracks:
        track_type = getattr(track, "type", None)
        if track_type:
            sport = str(track_type).strip().lower()
            break
    if sport:
        result[-1]["sport"] = sport

    return result, coords, has_ele


def _filter_outliers(raw: list) -> list:
    """Drop points that imply an impossible speed."""
    if len(raw) < 3:
        return raw

    kept = [raw[0]]
    dropped = 0
    for pt in raw[1:]:
        prev = kept[-1]
        dt = (pt["time"] - prev["time"]).total_seconds()
        if dt <= 0:
            dropped += 1
            continue

        speed = None
        if (prev.get("lat") is not None and prev.get("lon") is not None
                and pt.get("lat") is not None and pt.get("lon") is not None):
            speed = haversine(prev["lat"], prev["lon"],
                              pt["lat"], pt["lon"]) / dt
        elif (prev.get("distance_m") is not None
              and pt.get("distance_m") is not None):
            speed = (pt["distance_m"] - prev["distance_m"]) / dt

        if speed is not None and speed > GPS_MAX_SPEED_MPS:
            dropped += 1
            continue
        kept.append(pt)

    if dropped:
        print(f"   Outliers  : dropped {dropped} point(s) above "
              f"{GPS_MAX_SPEED_MPS * 3.6:.0f} km/h")
    if len(kept) < 2:
        sys.exit("❌  Track has fewer than 2 valid points after outlier removal.")
    return kept


def _gps_segment_distance(raw, i):
    a, b = raw[i - 1], raw[i]
    if (a.get("lat") is not None and a.get("lon") is not None
            and b.get("lat") is not None and b.get("lon") is not None):
        return haversine(a["lat"], a["lon"], b["lat"], b["lon"])
    return None


def _footpod_segment_distance(raw, i):
    a, b = raw[i - 1], raw[i]
    dt = (b["time"] - a["time"]).total_seconds()
    da, db = a.get("distance_m"), b.get("distance_m")
    if da is not None and db is not None and db >= da:
        return db - da
    speed = b.get("speed_mps")
    if speed is not None and speed >= 0.0:
        return speed * dt
    return None


def _segment_distance(raw, i, use_footpod, allow_fallback=True):
    if use_footpod:
        distance = _footpod_segment_distance(raw, i)
        if distance is not None:
            return distance
        if not allow_fallback:
            return 0.0
    distance = _gps_segment_distance(raw, i)
    return distance if distance is not None else 0.0


def _process_raw_track(raw, source: str = "auto"):
    raw.sort(key=lambda p: p["time"])
    raw = _filter_outliers(raw)
    t0 = raw[0]["time"]

    has_gps = any(p.get("lat") is not None and p.get("lon") is not None
                  for p in raw)
    has_footpod = any(
        (p.get("distance_m") is not None and p["distance_m"] > 0)
        or (p.get("speed_mps") is not None and p["speed_mps"] > 0)
        for p in raw
    )
    if not has_gps and not has_footpod:
        sys.exit("❌  No GPS positions and no footpod distance data.")
    if source == "footpod" and not has_footpod:
        sys.exit("❌  Footpod data not found. Use --source auto or --source gps.")
    if source == "gps" and not has_gps:
        sys.exit("❌  GPS positions not found. Use --source auto or "
                 "--source footpod.")

    if source == "auto":
        use_footpod = has_footpod
    else:
        use_footpod = source == "footpod"
    allow_fallback = source == "auto"

    has_ele = any(p["ele"] is not None for p in raw)

    # Smooth elevation with a centred moving average. GPS barometric
    # elevation has quantisation noise that inflates gain. Short tracks
    # use a smaller window so the profile is not flattened.
    if has_ele:
        smooth = max(3, min(10, len(raw) // 5))
        raw_eles = [p["ele"] for p in raw]
        smoothed_eles = []
        for i in range(len(raw_eles)):
            lo = max(0, i - smooth // 2)
            hi = min(len(raw_eles), i + smooth // 2 + 1)
            vals = [e for e in raw_eles[lo:hi] if e is not None]
            smoothed_eles.append(sum(vals) / len(vals) if vals else raw_eles[i])
        for i, p in enumerate(raw):
            p["ele"] = smoothed_eles[i]

    result = []
    cum_dist_m = 0.0
    moving_s = 0.0
    power_sum = 0.0
    power_time = 0.0

    seg_dist = [0.0] * len(raw)
    seg_time = [0.0] * len(raw)
    for i in range(1, len(raw)):
        seg_dist[i] = _segment_distance(raw, i, use_footpod, allow_fallback)
        seg_time[i] = (raw[i]["time"] - raw[i - 1]["time"]).total_seconds()

    for i, pt in enumerate(raw):
        elapsed = (pt["time"] - t0).total_seconds()

        if i > 0:
            cum_dist_m += seg_dist[i]
            if (seg_time[i] > 0
                    and seg_dist[i] / seg_time[i] >= MOVING_SPEED_MPS):
                moving_s += seg_time[i]

            # Average power over the segment. Use the previous point's
            # power for the interval, then the current point as fallback.
            power = raw[i - 1].get("power")
            if power is None:
                power = pt.get("power")
            if power is not None and seg_time[i] > 0:
                power_sum += float(power) * seg_time[i]
                power_time += seg_time[i]

            if use_footpod and pt.get("speed_mps") is not None:
                speed_mps = pt["speed_mps"]
                speed_kmh = (speed_mps * 3.6
                             if speed_mps is not None and speed_mps > 0.5
                             else None)
                pace = (60.0 / speed_kmh) if speed_kmh is not None else None
            else:
                # Rolling 30-second window.
                wdist, wtime = 0.0, 0.0
                j = i
                while j > 0 and wtime < 30:
                    wdist += seg_dist[j]
                    wtime += seg_time[j]
                    j -= 1
                spd_kmh = (wdist / wtime) * 3.6 if (wdist > 0 and wtime > 0) else 0.0
                speed_kmh = spd_kmh if spd_kmh > 0.5 else None
                pace = (60.0 / speed_kmh) if speed_kmh is not None else None

            # Rolling ~100 m horizontal distance window.
            slope_pct = None
            if has_ele and pt["ele"] is not None:
                sdist = 0.0
                sele_end = pt["ele"]
                sele_start = None
                k = i
                while k > 0 and sdist < 100:
                    sdist += seg_dist[k]
                    sele_start = raw[k - 1]["ele"]
                    k -= 1
                if (sdist > 5
                        and sele_start is not None
                        and sele_end is not None):
                    slope_pct = (sele_end - sele_start) / sdist * 100.0
        else:
            pace = None
            speed_kmh = None
            slope_pct = None

        if use_footpod and pt.get("distance_m") is not None:
            dist_km = pt["distance_m"] / 1000.0
        else:
            dist_km = cum_dist_m / 1000.0

        avg_pace_km = cum_dist_m / 1000.0
        avg_pace = (moving_s / 60.0 / avg_pace_km
                    if avg_pace_km > 0.05 and moving_s > 0 else None)
        avg_speed = (avg_pace_km / (moving_s / 3600.0)
                     if avg_pace_km > 0.05 and moving_s > 0 else None)
        avg_power = (power_sum / power_time if power_time > 0 else None)

        result.append({
            "elapsed_s": elapsed,
            "distance_km": dist_km,
            "pace_min_km": pace,
            "avg_pace_min_km": avg_pace,
            "speed_kmh": speed_kmh,
            "avg_speed_kmh": avg_speed,
            "hr": pt.get("hr"),
            "cadence": pt.get("cadence"),
            "power": pt.get("power"),
            "avg_power": avg_power,
            "temperature": pt.get("temperature"),
            "slope_pct": slope_pct,
            "ele_m": pt["ele"],
            "moving_s": moving_s,
            "lat": pt.get("lat"),
            "lon": pt.get("lon"),
        })

    result[-1]["data_source"] = "footpod" if use_footpod else "gps"

    coords = [(p["lat"], p["lon"]) for p in raw
              if p.get("lat") is not None and p.get("lon") is not None]
    return result, coords, has_ele


def track_totals(data: list) -> tuple:
    """Return total ascent and descent in metres.

    Use the FIT session totals when the file provides them. Otherwise use
    a hysteresis filter on the elevation samples. The filter ignores small
    noise but keeps a gradual climb, because the reference value moves only
    after the change passes the threshold.
    """
    if not data:
        return 0.0, 0.0

    last = data[-1]
    if last.get("total_ascent_m") is not None:
        ascent = float(last["total_ascent_m"])
        descent = float(last.get("total_descent_m") or 0.0)
        return ascent, descent

    ascent = 0.0
    descent = 0.0
    reference = None
    for d in data:
        ele = d.get("ele_m")
        if ele is None:
            continue
        if reference is None:
            reference = ele
            continue
        delta = ele - reference
        if delta >= ELE_GAIN_THRESHOLD_M - 1e-9:
            ascent += delta
            reference = ele
        elif delta <= -ELE_GAIN_THRESHOLD_M + 1e-9:
            descent += -delta
            reference = ele
    return ascent, descent


def auto_hr_range(data: list):
    """Return a rounded 5th-95th percentile heart-rate range."""
    values = sorted(d["hr"] for d in data if d.get("hr") is not None)
    if not values:
        return None, None

    def percentile(p):
        idx = int(round(p * (len(values) - 1)))
        return values[max(0, min(len(values) - 1, idx))]

    lo, hi = percentile(0.05), percentile(0.95)
    if hi - lo < 5:
        lo, hi = values[0], values[-1]
    lo = int(math.floor(lo / 5.0) * 5)
    hi = int(math.ceil(hi / 5.0) * 5)
    if hi <= lo:
        hi = lo + 5
    return lo, hi


def _lerp(va, vb, frac):
    if va is None or vb is None:
        return va if vb is None else vb
    return va + frac * (vb - va)


def _round_or_none(value):
    return None if value is None else int(round(value))


def interpolate(data, t_s):
    if t_s <= data[0]["elapsed_s"]:
        return data[0]
    if t_s >= data[-1]["elapsed_s"]:
        return data[-1]

    lo, hi = 0, len(data) - 1
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if data[mid]["elapsed_s"] <= t_s:
            lo = mid
        else:
            hi = mid

    a, b = data[lo], data[hi]
    frac = (t_s - a["elapsed_s"]) / (b["elapsed_s"] - a["elapsed_s"] + 1e-9)

    return {
        "elapsed_s": t_s,
        "distance_km": _lerp(a["distance_km"], b["distance_km"], frac),
        "pace_min_km": _lerp(a["pace_min_km"], b["pace_min_km"], frac),
        "avg_pace_min_km": _lerp(a.get("avg_pace_min_km"),
                                 b.get("avg_pace_min_km"), frac),
        "speed_kmh": _lerp(a["speed_kmh"], b["speed_kmh"], frac),
        "avg_speed_kmh": _lerp(a.get("avg_speed_kmh"),
                               b.get("avg_speed_kmh"), frac),
        "hr": _round_or_none(_lerp(a.get("hr"), b.get("hr"), frac)),
        "cadence": _round_or_none(_lerp(a.get("cadence"), b.get("cadence"), frac)),
        "power": _round_or_none(_lerp(a.get("power"), b.get("power"), frac)),
        "avg_power": _round_or_none(_lerp(a.get("avg_power"),
                                          b.get("avg_power"), frac)),
        "temperature": _lerp(a.get("temperature"), b.get("temperature"), frac),
        "slope_pct": _lerp(a["slope_pct"], b["slope_pct"], frac),
        "ele_m": _lerp(a.get("ele_m"), b.get("ele_m"), frac),
        "moving_s": _lerp(a.get("moving_s"), b.get("moving_s"), frac),
        "lat": _lerp(a["lat"], b["lat"], frac),
        "lon": _lerp(a["lon"], b["lon"], frac),
    }


# ============================================================
# Splits and compare
# ============================================================

@dataclass(frozen=True)
class Split:
    index: int
    distance_km: float
    elapsed_s: float
    split_s: float
    label: str


def elapsed_at_distance(data, target_km):
    """Return the elapsed time at a distance, or None past the track end."""
    if not data:
        return None
    if target_km <= data[0]["distance_km"]:
        return data[0]["elapsed_s"]
    if target_km > data[-1]["distance_km"]:
        return None

    lo, hi = 0, len(data) - 1
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if data[mid]["distance_km"] <= target_km:
            lo = mid
        else:
            hi = mid

    a, b = data[lo], data[hi]
    span = b["distance_km"] - a["distance_km"]
    if span <= 0:
        return a["elapsed_s"]
    frac = (target_km - a["distance_km"]) / span
    return a["elapsed_s"] + frac * (b["elapsed_s"] - a["elapsed_s"])


def compute_splits(data, units: str = "metric") -> list:
    labels = unit_labels(units)
    split_km = labels["split_km"]
    unit_name = labels["distance"]
    total_km = data[-1]["distance_km"]
    splits = []
    previous_s = 0.0
    index = 1
    while index * split_km <= total_km + 1e-9:
        target = index * split_km
        elapsed = elapsed_at_distance(data, target)
        if elapsed is None:
            break
        splits.append(Split(
            index=index,
            distance_km=target,
            elapsed_s=elapsed,
            split_s=elapsed - previous_s,
            label=f"{index} {unit_name}",
        ))
        previous_s = elapsed
        index += 1
    return splits


def active_split(splits, elapsed_s):
    active = None
    for split in splits:
        if split.elapsed_s <= elapsed_s <= split.elapsed_s + SPLIT_BANNER_S:
            active = split
        elif split.elapsed_s > elapsed_s:
            break
    return active


class CompareTrack:
    """Second activity, indexed by distance, for a time delta."""

    def __init__(self, data):
        self.distances = [d["distance_km"] for d in data]
        self.times = [d["elapsed_s"] for d in data]

    @property
    def total_km(self):
        return self.distances[-1] if self.distances else 0.0

    def elapsed_at(self, distance_km):
        if not self.distances:
            return None
        if distance_km <= self.distances[0]:
            return self.times[0]
        if distance_km > self.distances[-1]:
            return None

        i = bisect.bisect_right(self.distances, distance_km) - 1
        if i >= len(self.distances) - 1:
            return self.times[-1]
        d0, d1 = self.distances[i], self.distances[i + 1]
        if d1 <= d0:
            return self.times[i]
        frac = (distance_km - d0) / (d1 - d0)
        return self.times[i] + frac * (self.times[i + 1] - self.times[i])

    def delta(self, distance_km, elapsed_s):
        other = self.elapsed_at(distance_km)
        if other is None:
            return None
        return elapsed_s - other


# ============================================================
# Mini-map
# ============================================================

def _merc_x(lon):
    return (lon + 180.0) / 360.0


def _merc_y(lat):
    r = math.radians(max(-85.0, min(85.0, lat)))
    return (1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0


class MiniMap:
    COL_OUTLINE = (0, 0, 0, 255)
    COL_DOT = (255, 70, 70, 255)
    COL_START = (80, 220, 80, 255)
    TRACK_W = 3
    DONE_W = 4

    def __init__(self, coords, size: int, bg_alpha: int,
                 outline_width: int = 2, base_color=(255, 255, 255, 255),
                 accent_color=DEFAULT_ACCENT):
        self.size = size
        self.n = len(coords)
        self.outline_width = outline_width
        self.col_track = base_color
        self.col_ring = base_color
        self.col_done = accent_color
        pad = max(16, int(size * 0.08))
        inner = size - 2 * pad

        xs = [_merc_x(lon) for _, lon in coords]
        ys = [_merc_y(lat) for lat, _ in coords]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        rx, ry = xmax - xmin or 1e-9, ymax - ymin or 1e-9
        scale = min(inner / rx, inner / ry)
        ox = pad + (inner - rx * scale) / 2.0
        oy = pad + (inner - ry * scale) / 2.0

        self.px = [ox + (x - xmin) * scale for x in xs]
        self.py = [oy + (y - ymin) * scale for y in ys]

        self._start_r = max(4, round(size * 0.016))
        self._finish_r = max(5, round(size * 0.020))
        self._dot_r = max(8, round(size * 0.025))

        # Static background: the dim full track.
        self._bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(self._bg)
        pts = list(zip(self.px, self.py))
        if len(pts) >= 2:
            ow = self.outline_width
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=self.COL_OUTLINE,
                       width=self.TRACK_W + ow * 2)
            for i in range(len(pts) - 1):
                d.line([pts[i], pts[i + 1]], fill=self.col_track,
                       width=self.TRACK_W)

        # The done track is built one segment at a time.
        self._track_img = self._bg.copy()
        self._last_cur = -1
        self._cache_cur = -1
        self._cache_img = None

    def _dot(self, draw, x, y, color, r=8):
        ring = max(2, r // 4)
        draw.ellipse([(x - r - ring, y - r - ring),
                      (x + r + ring, y + r + ring)], fill=self.col_ring)
        draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=color)

    @staticmethod
    def _finish_marker(img, x, y, r):
        """Draw a black/white checkered finish disc with a white rim."""
        r = int(max(4, r))
        n = 2 * r + 1
        grid = 3
        tile = n / grid
        plate = Image.new("RGBA", (n, n), (255, 255, 255, 255))
        pd = ImageDraw.Draw(plate)
        for i in range(grid):
            for j in range(grid):
                if (i + j) % 2:
                    pd.rectangle([i * tile, j * tile,
                                  (i + 1) * tile - 1, (j + 1) * tile - 1],
                                 fill=(0, 0, 0, 255))

        mask = Image.new("L", (n, n), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, n - 1, n - 1], fill=255)

        x0, y0 = int(round(x - r)), int(round(y - r))
        rim = max(2, r // 6)
        d = ImageDraw.Draw(img)
        d.ellipse([x0 - rim, y0 - rim,
                   x0 + n + rim - 1, y0 + n + rim - 1],
                  fill=(255, 255, 255, 255))
        img.paste(plate, (x0, y0), mask)
        d.ellipse([x0, y0, x0 + n - 1, y0 + n - 1],
                  outline=(0, 0, 0, 255), width=max(1, r // 5))

    def render(self, elapsed_frac: float) -> Image.Image:
        cur = min(int(elapsed_frac * (self.n - 1)), self.n - 1)
        if cur == self._cache_cur:
            return self._cache_img

        if cur < self._last_cur:
            # A seek backwards. Rebuild the done track.
            self._track_img = self._bg.copy()
            self._last_cur = -1

        d = ImageDraw.Draw(self._track_img)
        ow = self.outline_width
        for i in range(max(1, self._last_cur + 1), cur + 1):
            d.line([(self.px[i - 1], self.py[i - 1]),
                    (self.px[i], self.py[i])],
                   fill=self.COL_OUTLINE, width=self.DONE_W + ow * 2)
            d.line([(self.px[i - 1], self.py[i - 1]),
                    (self.px[i], self.py[i])],
                   fill=self.col_done, width=self.DONE_W)
        self._last_cur = max(self._last_cur, cur)

        img = self._track_img.copy()
        md = ImageDraw.Draw(img)
        self._dot(md, self.px[0], self.py[0], self.COL_START,
                  r=self._start_r)
        self._dot(md, self.px[cur], self.py[cur], self.COL_DOT,
                  r=self._dot_r)
        self._finish_marker(img, self.px[-1], self.py[-1], self._finish_r)

        self._cache_cur = cur
        self._cache_img = img
        return img


# ============================================================
# Profile graph
# ============================================================

class ProfileGraph:
    """Full activity profile with a playhead.

    The graph can show elevation, speed, pace, or heart rate. The x axis is
    distance. Elevation fills use the slope colour palette. The elevation
    view also shows the current cumulative gain at the playhead.
    """

    METRIC_LABELS = {
        "elevation": "ELEVATION",
        "speed": "SPEED",
        "pace": "PACE",
        "hr": "HEART RATE",
    }
    METRIC_COLORS = {
        "speed": (90, 170, 255, 255),
        "pace": (255, 180, 90, 255),
        "hr": (255, 90, 90, 255),
    }
    _SLOPE_COLORS = [
        (2, (100, 220, 100, 255)),   # flat    – green
        (5, (255, 210, 0, 255)),     # gentle  – yellow
        (10, (255, 140, 0, 255)),    # steep   – orange
        (99, (255, 60, 60, 255)),    # severe  – red
    ]
    COL_FILL_DEFAULT = (100, 160, 220, 255)
    COL_LINE = (255, 255, 255, 255)
    COL_GRID = (0, 0, 0, 255)

    def __init__(self, data: list, metric: str = "elevation",
                 width: int = 480, height: int = 160, bg_alpha: int = 160,
                 outline_width: int = 2, font_small=None,
                 base_color=COL_LINE, units: str = "metric",
                 accent_color=DEFAULT_ACCENT, show_gain: bool = True):
        self.metric = metric
        self.width = width
        self.height = height
        self.outline_width = outline_width
        self.col_line = base_color
        self.col_label = base_color
        self.col_ring = base_color
        self.outline_color = ((255, 255, 255, 255)
                              if sum(base_color[:3]) < 384
                              else (0, 0, 0, 255))
        self.col_done = accent_color
        self.units = units
        self.show_gain = show_gain
        self._font_small = font_small

        pad_left = max(36, int(width * 0.10))
        pad_right = max(12, int(width * 0.04))
        pad_y = max(12, int(height * 0.10))
        self._pad_left = pad_left
        self._pad_right = pad_right
        self._pad_y = pad_y
        self._inner_w = max(10, width - pad_left - pad_right)
        self._inner_h = height - 2 * pad_y

        self._dists = [d["distance_km"] for d in data]
        self._slopes = [d.get("slope_pct") for d in data]
        self._n = len(data)
        key = GRAPH_KEYS.get(metric, "ele_m")
        values = [d.get(key) for d in data]

        # Convert display values to the selected unit system.
        converted = []
        for value in values:
            if value is None:
                converted.append(None)
            elif metric == "elevation":
                converted.append(ele_to_units(value, units))
            elif metric == "speed":
                converted.append(speed_to_units(value, units))
            elif metric == "pace":
                converted.append(pace_to_units(value, units))
            else:
                converted.append(value)
        self._values = converted

        self._has_data = any(v is not None for v in self._values)
        dist_max = self._dists[-1] if self._dists else 1.0
        self._dist_max = dist_max or 1.0

        # Current cumulative elevation gain up to each sample. The graph
        # label uses this value, so it follows the playhead.
        self._gain_prefix = None
        if metric == "elevation" and self._has_data:
            threshold = (ELE_GAIN_THRESHOLD_M if units == "metric"
                         else ELE_GAIN_THRESHOLD_M / 0.3048)
            threshold -= 1e-6
            prefix = []
            gain = 0.0
            reference = None
            for value in self._values:
                if value is not None:
                    if reference is None:
                        reference = value
                    else:
                        delta = value - reference
                        if delta >= threshold:
                            gain += delta
                            reference = value
                        elif delta <= -threshold:
                            reference = value
                prefix.append(gain)
            self._gain_prefix = prefix

        if self._has_data:
            valid = [v for v in self._values if v is not None]
            vmin, vmax = min(valid), max(valid)
            span = vmax - vmin
            if span <= 0:
                span = max(1.0, abs(vmax) * 0.1)
            lo = vmin - span * 0.05
            hi = vmax + span * 0.15
            if metric in ("speed", "pace", "hr"):
                lo = max(0.0, lo)
            self._lo = lo
            self._hi = hi
            self._step = self._nice_step(hi - lo, 4)

        self._bg = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        d = ImageDraw.Draw(self._bg)
        if self._has_data:
            self._pts = self._compute_pts()
            self._draw_static(d, font_small)

        self._done_img = self._bg.copy()
        self._last_cur = -1
        self._cache_cur = -1
        self._cache_img = None

    @staticmethod
    def _nice_step(span, target):
        raw = span / max(1, target)
        magnitude = 10 ** math.floor(math.log10(max(raw, 1e-9)))
        for mult in (1, 2, 2.5, 5, 10):
            step = mult * magnitude
            if step >= raw:
                return step
        return 10 * magnitude

    def _value_to_y(self, value):
        frac = (value - self._lo) / (self._hi - self._lo)
        return self._pad_y + self._inner_h * (1.0 - frac)

    def _dist_to_x(self, dist):
        return self._pad_left + self._inner_w * (dist / self._dist_max)

    def _compute_pts(self):
        pts = []
        for i, value in enumerate(self._values):
            if value is None:
                continue
            pts.append((self._dist_to_x(self._dists[i]),
                        self._value_to_y(value), i))
        return pts

    @staticmethod
    def _slope_col(slope):
        if slope is None:
            return ProfileGraph.COL_FILL_DEFAULT
        value = abs(slope)
        for threshold, colour in ProfileGraph._SLOPE_COLORS:
            if value < threshold:
                return colour
        return ProfileGraph._SLOPE_COLORS[-1][1]

    def _fill_color(self, data_index):
        if self.metric == "elevation":
            return self._slope_col(self._slopes[data_index])
        return self.METRIC_COLORS.get(self.metric, self.COL_FILL_DEFAULT)

    def _unit_hint(self):
        if self.metric == "elevation":
            return "ft" if self.units == "imperial" else "m"
        if self.metric == "speed":
            return "mph" if self.units == "imperial" else "km/h"
        if self.metric == "pace":
            return "min/mi" if self.units == "imperial" else "min/km"
        return "bpm"

    def _format_tick(self, value):
        if self.metric == "pace":
            return _fmt_minutes(value)
        if self.metric == "speed" and self._step < 1:
            return f"{value:.1f}"
        return f"{value:.0f}"

    def _draw_static(self, d, font_small):
        px, py = self._pad_left, self._pad_y
        iw, ih = self._inner_w, self._inner_h
        pts = self._pts

        step = self._step
        tick = math.ceil(self._lo / step) * step
        ticks = []
        while tick <= self._hi + step * 0.01:
            gy = self._value_to_y(tick)
            if py <= gy <= py + ih:
                ticks.append((gy, tick))
            tick += step

        for gy, _ in ticks:
            d.line([(px, gy), (px + iw, gy)], fill=self.COL_GRID, width=2)

        if len(pts) >= 2:
            bottom = py + ih
            for i in range(len(pts) - 1):
                x0, y0, idx0 = pts[i]
                x1, y1, _ = pts[i + 1]
                d.polygon([(x0, y0), (x1, y1), (x1, bottom), (x0, bottom)],
                          fill=self._fill_color(idx0))

        text_h = getattr(font_small, "size", 12) if font_small else 12
        show_labels = bool(font_small) and self.width >= 200 and self.height >= 70

        # Tick labels sit in the left gutter, clear of the profile fill.
        if show_labels:
            for gy, marker in ticks:
                label = self._format_tick(marker)
                tw = d.textlength(label, font=font_small)
                draw_outlined_text(
                    d, (px - int(tw) - 5, gy - int(text_h * 0.55)),
                    label, font_small, self.col_label,
                    self.outline_color, self.outline_width
                )

        # Metric title at the top left. The unit is part of the title.
        if show_labels and self.width >= 280 and self.height >= 90:
            title = (f"{self.METRIC_LABELS[self.metric]} "
                     f"({self._unit_hint()})")
            draw_outlined_text(
                d, (px + 4, py + 2), title,
                font_small, self.col_label, self.outline_color,
                self.outline_width
            )

        if len(pts) >= 2:
            line_pts = [(x, y) for x, y, _ in pts]
            ow = self.outline_width
            if ow > 0:
                d.line(line_pts, fill=self.outline_color, width=ow * 2 + 1)
            d.line(line_pts, fill=self.col_line, width=2)

    def render(self, elapsed_frac: float) -> Image.Image:
        if not self._has_data or len(self._pts) < 2:
            return self._bg

        pts = self._pts
        cur = min(int(elapsed_frac * (len(pts) - 1)), len(pts) - 1)
        if cur == self._cache_cur:
            return self._cache_img

        if cur < self._last_cur:
            self._done_img = self._bg.copy()
            self._last_cur = -1

        d = ImageDraw.Draw(self._done_img)
        for i in range(max(1, self._last_cur + 1), cur + 1):
            d.line([(pts[i - 1][0], pts[i - 1][1]),
                    (pts[i][0], pts[i][1])],
                   fill=self.col_done, width=2)
        self._last_cur = max(self._last_cur, cur)

        img = self._done_img.copy()
        md = ImageDraw.Draw(img)

        # Playhead
        px_head = pts[cur][0]
        md.line([(px_head, self._pad_y),
                 (px_head, self._pad_y + self._inner_h)],
                fill=self.col_done, width=2)
        py_head = pts[cur][1]
        r = 5
        md.ellipse([(px_head - r - 1, py_head - r - 1),
                    (px_head + r + 1, py_head + r + 1)],
                   fill=self.col_ring)
        md.ellipse([(px_head - r, py_head - r),
                    (px_head + r, py_head + r)],
                   fill=self.col_done)

        # Current cumulative elevation gain at the playhead.
        if (self.metric == "elevation" and self.show_gain
                and self._gain_prefix is not None
                and self._font_small is not None
                and self.width >= 380 and self.height >= 90):
            data_index = pts[cur][2]
            gain = self._gain_prefix[data_index]
            label = f"GAIN +{gain:.0f} {self._unit_hint()}"
            tw = md.textlength(label, font=self._font_small)
            draw_outlined_text(
                md,
                (self._pad_left + self._inner_w - int(tw) - 3,
                 self._pad_y + 2),
                label, self._font_small, self.col_label,
                self.outline_color, self.outline_width,
            )

        self._cache_cur = cur
        self._cache_img = img
        return img


# ============================================================
# Text rendering helpers
# ============================================================

def load_font(size: int, font_path: str | None = None):
    """Load a bold TrueType face. Every overlay text uses bold."""
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception as exc:
            sys.exit(f"❌  Cannot load font {font_path}: {exc}")

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    try:
        fc = subprocess.run(
            ["fc-match", "-f", "%{file}", "sans-serif:bold"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if fc and Path(fc).exists():
            return ImageFont.truetype(fc, size)
    except Exception:
        pass
    return ImageFont.load_default()


def draw_outlined_text(draw, xy, text, font, fill, outline_fill, outline_width):
    """Draw text with a solid outline around the glyphs."""
    ow = outline_width
    if ow <= 0:
        draw.text(xy, text, font=font, fill=fill)
        return
    try:
        draw.text(xy, text, font=font, fill=fill,
                  stroke_width=ow, stroke_fill=outline_fill)
        return
    except TypeError:
        pass
    x, y = xy
    for dx in range(-ow, ow + 1):
        for dy in range(-ow, ow + 1):
            if dx == 0 and dy == 0:
                continue
            draw.text((x + dx, y + dy), text, font=font, fill=outline_fill)
    draw.text(xy, text, font=font, fill=fill)


class TextCache:
    """Cache outlined text sprites. Repeated strings become a cheap paste."""

    def __init__(self, max_entries: int = 256):
        self._cache = OrderedDict()
        self._max = max_entries

    def draw(self, img, xy, text, font, fill, outline_fill, outline_width,
             opacity: float = 1.0):
        key = (text, id(font), fill, outline_fill, outline_width)
        entry = self._cache.get(key)
        if entry is not None:
            self._cache.move_to_end(key)
        else:
            try:
                x0, y0, x1, y1 = font.getbbox(text, stroke_width=outline_width)
            except (AttributeError, TypeError):
                draw_outlined_text(ImageDraw.Draw(img), xy, text, font,
                                   fill, outline_fill, outline_width)
                return
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                return
            sprite = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ImageDraw.Draw(sprite).text(
                (-x0, -y0), text, font=font, fill=fill,
                stroke_width=outline_width, stroke_fill=outline_fill)
            entry = (sprite, x0, y0)
            self._cache[key] = entry
            if len(self._cache) > self._max:
                self._cache.popitem(last=False)

        sprite, x0, y0 = entry
        if opacity < 1.0:
            sprite = sprite.copy()
            sprite.putalpha(sprite.getchannel("A").point(
                lambda a: int(a * opacity + 0.5)))
        img.alpha_composite(sprite, (int(xy[0] + x0), int(xy[1] + y0)))


def slope_color(slope_pct):
    """Return an RGBA colour that reflects slope severity."""
    if slope_pct is None:
        return DEFAULT_ACCENT
    value = abs(slope_pct)
    if value < 2:
        return (100, 220, 100, 255)   # flat – green
    if value < 5:
        return (255, 210, 0, 255)     # moderate – yellow
    if value < 10:
        return (255, 140, 0, 255)     # steep – orange
    return (255, 60, 60, 255)         # very steep – red


def hr_color(hr, min_hr, max_hr):
    """Return an RGBA colour from white to red as HR moves from min to max."""
    if hr is None or min_hr is None or max_hr is None:
        return DEFAULT_ACCENT
    if max_hr <= min_hr:
        return DEFAULT_ACCENT
    if hr <= min_hr:
        return (255, 255, 255, 255)
    ratio = max(0.0, min(1.0, (hr - min_hr) / (max_hr - min_hr)))
    return (255, int(255 * (1.0 - ratio)), int(255 * (1.0 - ratio)), 255)


def corner_xy(pos, W, H, w, h, margin=MARGIN):
    if pos == "top-left":
        return margin, margin
    if pos == "top-right":
        return W - w - margin, margin
    if pos == "bottom-left":
        return margin, H - h - margin
    return W - w - margin, H - h - margin


def _free_corner(preferred, occupied):
    for corner in (preferred,) + ALL_CORNERS:
        if corner not in occupied:
            return corner
    return preferred


# ============================================================
# Frame renderer
# ============================================================

@dataclass
class RenderConfig:
    width: int
    height: int
    font_big: object
    font_small: object
    font_medium: object
    stats_pos: str = "top-left"
    pace_pos: str = "top-right"
    map_pos: str = "bottom-right"
    graph_pos: str = "bottom-left"
    bg_alpha: int = 160
    outline_width: int = 2
    text_color: tuple = DEFAULT_TEXT
    background: str = "transparent"
    units: str = "metric"
    has_ele: bool = False
    show_slope: bool = True
    show_avg_pace: bool = True
    show_hr_color: bool = False
    avg_pace_transition: str = "slide"
    show_speed: bool = False
    show_cadence: bool = True
    show_power: bool = True
    show_avg_power: bool = False
    show_temperature: bool = False
    show_moving_time: bool = False
    show_progress_bar: bool = True
    progress_pos: str = "top"
    show_splits: bool = True
    show_elevation_stats: bool = True
    sport: str | None = None
    accent_color: tuple = DEFAULT_ACCENT
    ascent_m: float | None = None
    descent_m: float | None = None
    compare: CompareTrack | None = None
    min_hr: int | None = None
    max_hr: int | None = None


@dataclass
class _StatLine:
    label: str
    value: str
    colour: tuple | None = None


def measure_stat_block(lines, draw, font_big, font_small):
    max_w = 0
    for entry in lines:
        label, value = entry.label, entry.value
        max_w = max(max_w,
                    draw.textlength(label, font=font_small),
                    draw.textlength(value, font=font_big))
    return int(max_w) + PADDING * 2


def draw_stat_block(img, draw, lines, x, y,
                    font_big, font_small, outline_width,
                    text_color, text_cache, opacity: float = 1.0):
    lh_big = font_big.size if hasattr(font_big, "size") else 48
    lh_small = font_small.size if hasattr(font_small, "size") else 24
    label_color = tuple(
        min(255, c + 60) if c < 128 else max(0, c - 60)
        for c in text_color[:3]
    ) + (255,)
    cy = y + PADDING

    for entry in lines:
        value_color = entry.colour if entry.colour is not None else text_color
        if text_cache is not None:
            text_cache.draw(img, (x + PADDING, cy),
                            entry.label, font_small, label_color,
                            OUTLINE_COLOR, outline_width, opacity=opacity)
        else:
            draw_outlined_text(draw, (x + PADDING, cy),
                               entry.label, font_small, label_color,
                               OUTLINE_COLOR, outline_width)
        cy += lh_small + 4
        if text_cache is not None:
            text_cache.draw(img, (x + PADDING, cy),
                            entry.value, font_big, value_color,
                            OUTLINE_COLOR, outline_width, opacity=opacity)
        else:
            draw_outlined_text(draw, (x + PADDING, cy),
                               entry.value, font_big, value_color,
                               OUTLINE_COLOR, outline_width)
        cy += int(lh_big * LINE_SPACING) + 4


_SPRING_KEYS = [
    (0.00, 0.000),
    (0.28, 1.080),
    (0.50, 0.956),
    (0.70, 1.030),
    (0.86, 0.990),
    (1.00, 1.000),
]
_SPRING_START_SLOPE = 3.8


def ease_out_spring(progress: float) -> float:
    """Two damped overshoot waves: +8 %, then a weaker second wave."""
    p = max(0.0, min(1.0, progress))
    for i in range(len(_SPRING_KEYS) - 1):
        p0, x0 = _SPRING_KEYS[i]
        p1, x1 = _SPRING_KEYS[i + 1]
        if p <= p1:
            t = (p - p0) / (p1 - p0)
            m0 = _SPRING_START_SLOPE if i == 0 else 0.0
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            return x0 * h00 + (p1 - p0) * m0 * h10 + x1 * h01
    return 1.0


def _luminance(colour) -> float:
    return 0.299 * colour[0] + 0.587 * colour[1] + 0.114 * colour[2]


class FrameRenderer:
    def __init__(self, config: RenderConfig, minimap=None, graph=None):
        self.cfg = config
        self.minimap = minimap
        self.graph = graph
        self.text_cache = TextCache()
        self.splits: list = []
        self._pace_rect = None

    def _build_stat_lines(self, state) -> list:
        cfg = self.cfg
        units = cfg.units
        labels = unit_labels(units)
        lines = [_StatLine("TIME", fmt_time(state["elapsed_s"]))]

        if cfg.show_moving_time and state.get("moving_s") is not None:
            lines.append(_StatLine("MOVING", fmt_time(state["moving_s"])))

        lines.append(_StatLine("DIST", fmt_distance(state["distance_km"], units)))

        if cfg.has_ele and cfg.show_slope:
            lines.append(_StatLine(
                "SLOPE", fmt_slope(state["slope_pct"]),
                slope_color(state["slope_pct"]),
            ))

        if state.get("hr") is not None:
            colour = (hr_color(state["hr"], cfg.min_hr, cfg.max_hr)
                      if cfg.show_hr_color else cfg.text_color)
            lines.append(_StatLine("HR", f"{state['hr']} bpm", colour))

        if cfg.show_cadence and state.get("cadence") is not None:
            cadence_unit = ("spm" if cfg.sport and "run" in cfg.sport
                            else "rpm")
            lines.append(_StatLine(
                "CADENCE", f"{state['cadence']} {cadence_unit}"
            ))

        if cfg.show_power and state.get("power") is not None:
            lines.append(_StatLine("POWER", f"{state['power']} W"))

        if cfg.show_avg_power and state.get("avg_power") is not None:
            lines.append(_StatLine("AVG POWER", f"{state['avg_power']} W"))

        if cfg.show_temperature and state.get("temperature") is not None:
            lines.append(_StatLine(
                "TEMP", fmt_temp(state["temperature"], units)
            ))

        # Show the elevation totals in the stat block when the graph does
        # not show them itself.
        if (cfg.show_elevation_stats and cfg.has_ele
                and cfg.ascent_m is not None and cfg.descent_m is not None
                and (self.graph is None or self.graph.metric != "elevation")):
            unit = labels["elevation"]
            ascent = ele_to_units(cfg.ascent_m, units)
            descent = ele_to_units(cfg.descent_m, units)
            lines.append(_StatLine(
                "ELEV", f"+{ascent:.0f} / -{descent:.0f} {unit}"
            ))

        return lines

    def _draw_stats(self, img, draw, state, avg_pace_progress):
        cfg = self.cfg
        W, H = cfg.width, cfg.height
        units = cfg.units
        labels = unit_labels(units)

        lines = self._build_stat_lines(state)
        lh_big = cfg.font_big.size if hasattr(cfg.font_big, "size") else 48
        lh_small = cfg.font_small.size if hasattr(cfg.font_small, "size") else 24
        row_h = int(lh_big * LINE_SPACING) + lh_small + 8

        block_w = measure_stat_block(lines, draw, cfg.font_big, cfg.font_small)
        block_h = row_h * len(lines) + PADDING * 2
        sx, sy = corner_xy(cfg.stats_pos, W, H, block_w, block_h)
        draw_stat_block(img, draw, lines, sx, sy,
                        cfg.font_big, cfg.font_small, cfg.outline_width,
                        cfg.text_color, self.text_cache)

        if cfg.show_speed:
            stat_label = "SPEED"
            avg_label = "AVG SPEED"
            stat_value = fmt_speed(state.get("speed_kmh"), units)
            avg_value = fmt_speed(state.get("avg_speed_kmh"), units)
            avg_ready = (cfg.show_avg_pace
                         and state.get("avg_speed_kmh") is not None
                         and avg_pace_progress > 0)
        else:
            stat_label = "PACE"
            avg_label = "AVG PACE"
            stat_value = f"{fmt_pace(state['pace_min_km'], units)} {labels['pace']}"
            avg_value = (f"{fmt_pace(state.get('avg_pace_min_km'), units)} "
                         f"{labels['pace']}")
            avg_ready = (cfg.show_avg_pace
                         and state.get("avg_pace_min_km") is not None
                         and avg_pace_progress > 0)

        stat_rows = 2 if cfg.show_avg_pace else 1
        measure_lines = [_StatLine(stat_label, stat_value)]
        if cfg.show_avg_pace:
            measure_lines.append(_StatLine(avg_label, avg_value))
        stat_w = measure_stat_block(measure_lines, draw,
                                    cfg.font_big, cfg.font_small)
        stat_h = row_h * stat_rows + PADDING * 2

        px, py = corner_xy(cfg.pace_pos, W, H, stat_w, stat_h)
        px, py = int(px), int(py)
        self._pace_rect = (px, py, stat_w, stat_h)

        draw_stat_block(img, draw, [_StatLine(stat_label, stat_value)],
                        px, py, cfg.font_big, cfg.font_small,
                        cfg.outline_width, cfg.text_color, self.text_cache)

        if avg_ready:
            if cfg.avg_pace_transition == "slide":
                ease = ease_out_spring(avg_pace_progress)
                start_x = W if px > W / 2 else -stat_w
                avg_x = start_x + (px - start_x) * ease
                avg_opacity = 1.0
            else:
                avg_x = px
                avg_opacity = min(max(avg_pace_progress, 0.0), 1.0)

            draw_stat_block(
                img, draw, [_StatLine(avg_label, avg_value)],
                int(avg_x), py + row_h, cfg.font_big, cfg.font_small,
                cfg.outline_width, cfg.text_color, self.text_cache,
                opacity=avg_opacity,
            )

    def _draw_compare(self, img, draw, state):
        cfg = self.cfg
        if cfg.compare is None:
            return

        delta = cfg.compare.delta(state["distance_km"], state["elapsed_s"])
        if delta is None:
            value = "--"
            colour = cfg.text_color
        else:
            value = fmt_delta(delta)
            if delta < -0.5:
                colour = (80, 220, 80, 255)
            elif delta > 0.5:
                colour = (255, 70, 70, 255)
            else:
                colour = cfg.text_color

        lines = [_StatLine("DELTA", value, colour)]
        lh_big = cfg.font_big.size if hasattr(cfg.font_big, "size") else 48
        lh_small = cfg.font_small.size if hasattr(cfg.font_small, "size") else 24
        row_h = int(lh_big * LINE_SPACING) + lh_small + 8
        w = measure_stat_block(lines, draw, cfg.font_big, cfg.font_small)
        h = row_h + PADDING * 2

        preferred = f"{'top' if cfg.stats_pos.startswith('top') else 'bottom'}-" \
                    f"{'right' if cfg.stats_pos.endswith('left') else 'left'}"
        occupied = {cfg.stats_pos, cfg.pace_pos}
        if self.minimap is not None:
            occupied.add(cfg.map_pos)
        if self.graph is not None:
            occupied.add(cfg.graph_pos)
        corner = _free_corner(preferred, occupied)
        if corner in occupied and self._pace_rect is not None:
            pace_x, pace_y, _, pace_h = self._pace_rect
            x = pace_x
            if pace_y < cfg.height / 2:
                y = pace_y + pace_h + 12
            else:
                y = pace_y - h - 12
            y = max(MARGIN, y)
        else:
            x, y = corner_xy(corner, cfg.width, cfg.height, w, h)
        draw_stat_block(img, draw, lines, x, y,
                        cfg.font_big, cfg.font_small, cfg.outline_width,
                        cfg.text_color, self.text_cache)

    def _draw_split_banner(self, img, draw, state):
        cfg = self.cfg
        if not cfg.show_splits or not self.splits:
            return
        split = active_split(self.splits, state["elapsed_s"])
        if split is None:
            return

        text = f"{split.label}   {fmt_time(split.split_s)}"
        text_h = getattr(cfg.font_medium, "size", 24)
        pad_x = max(10, int(text_h * 0.65))
        pad_y = max(6, int(text_h * 0.35))
        text_w = int(draw.textlength(text, font=cfg.font_medium))
        box_w = text_w + 2 * pad_x
        box_h = text_h + 2 * pad_y
        x = (cfg.width - box_w) // 2
        y = max(12, int(cfg.height * 0.02))
        radius = max(6, box_h // 4)

        try:
            draw.rounded_rectangle([x, y, x + box_w, y + box_h],
                                   radius=radius, fill=cfg.accent_color)
        except AttributeError:
            draw.rectangle([x, y, x + box_w, y + box_h],
                           fill=cfg.accent_color)

        text_colour = ((0, 0, 0, 255)
                       if _luminance(cfg.accent_color) > 140
                       else (255, 255, 255, 255))
        draw.text((x + pad_x, y + pad_y), text,
                  font=cfg.font_medium, fill=text_colour)

    def _draw_progress_bar(self, img, draw, elapsed_frac):
        cfg = self.cfg
        if not cfg.show_progress_bar:
            return

        frac = max(0.0, min(1.0, elapsed_frac))
        track = (200, 200, 200, 255)
        separator = (0, 0, 0, 180)
        position = cfg.progress_pos
        thickness = max(4, int(round(min(cfg.width, cfg.height) * 0.006)))

        if position in ("top", "bottom"):
            if position == "top":
                y0, y1 = 0, thickness
                separator_y = y1
            else:
                y0, y1 = cfg.height - thickness, cfg.height
                separator_y = y0 - 1
            draw.rectangle([0, y0, cfg.width, y1], fill=track)
            done = int(cfg.width * frac)
            if done > 0:
                draw.rectangle([0, y0, done, y1], fill=cfg.accent_color)
            draw.rectangle([0, separator_y, cfg.width, separator_y],
                           fill=separator)
            return

        if position == "left":
            x0, x1 = 0, thickness
            separator_x = x1
        else:
            x0, x1 = cfg.width - thickness, cfg.width
            separator_x = x0 - 1
        draw.rectangle([x0, 0, x1, cfg.height], fill=track)
        done = int(cfg.height * frac)
        if done > 0:
            draw.rectangle([x0, 0, x1, done], fill=cfg.accent_color)
        draw.rectangle([separator_x, 0, separator_x, cfg.height],
                       fill=separator)

    def render(self, state, elapsed_frac: float,
               avg_pace_progress: float = 1.0):
        cfg = self.cfg
        canvas_color = {
            "transparent": (0, 0, 0, 0),
            "greenscreen": (0, 255, 0, 255),
            "green": (0, 255, 0, 255),
            "grey": (128, 128, 128, 255),
            "gray": (128, 128, 128, 255),
            "black": (0, 0, 0, 255),
            "blue": (0, 0, 255, 255),
            "white": (255, 255, 255, 255),
        }.get(cfg.background, (0, 0, 0, 0))

        img = Image.new("RGBA", (cfg.width, cfg.height), canvas_color)
        draw = ImageDraw.Draw(img)

        self._draw_stats(img, draw, state, avg_pace_progress)
        self._draw_compare(img, draw, state)

        if self.minimap is not None:
            map_img = self.minimap.render(elapsed_frac)
            mx, my = corner_xy(cfg.map_pos, cfg.width, cfg.height,
                               self.minimap.size, self.minimap.size)
            img.alpha_composite(map_img, (mx, my))

        if self.graph is not None:
            graph_img = self.graph.render(elapsed_frac)
            gx, gy = corner_xy(cfg.graph_pos, cfg.width, cfg.height,
                               self.graph.width, self.graph.height)
            img.alpha_composite(graph_img, (gx, gy))

        self._draw_split_banner(img, draw, state)
        self._draw_progress_bar(img, draw, elapsed_frac)

        arr = np.asarray(img)
        if cfg.background == "transparent":
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA), True
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR), False


# ============================================================
# Video writer
# ============================================================

def _ffmpeg_has_encoder(ffmpeg: str, name: str) -> bool:
    try:
        res = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                             capture_output=True, text=True)
        out = (res.stdout or "") + (res.stderr or "")
        return name in out
    except OSError:
        return False


def _ffmpeg_error(err_file) -> str:
    err_file.seek(0)
    return err_file.read().decode(errors="replace").strip()[-400:]


def _required_encoders(codec: str, background: str):
    if codec == "hevc":
        names = ["libx265"]
        if background == "transparent":
            names.append("prores_ks")
        return names
    return [CODEC_ENCODERS[codec]]


def _pipe_command(ffmpeg, codec, background, W, H, fps, target_path):
    use_alpha = background == "transparent"
    pix_in = "bgra" if use_alpha else "bgr24"
    base = [
        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", pix_in,
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
    ]

    if codec == "h264":
        return base + [
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p", target_path,
        ]

    if codec == "webm":
        pix = "yuva420p" if use_alpha else "yuv420p"
        return base + [
            "-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0",
            "-row-mt", "1", "-auto-alt-ref", "0",
            "-pix_fmt", pix, target_path,
        ]

    # HEVC
    if use_alpha:
        return base + [
            "-c:v", "prores_ks", "-profile:v", "4444",
            "-pix_fmt", "yuva444p10le", target_path,
        ]
    pix = ("yuv444p" if background in ("greenscreen", "green")
           else "yuv420p")
    return base + [
        "-c:v", "libx265", "-crf", "18", "-preset", "fast",
        "-pix_fmt", pix, target_path,
    ]


def write_video(renderer: FrameRenderer, data, output_path, codec, background,
                W, H, fps, total_duration, speed, avg_start, gpx_dur):
    use_alpha = background == "transparent"
    if codec == "h264" and use_alpha:
        sys.exit("❌  H.264 cannot store alpha. Use --codec hevc or "
                 "--codec webm, or choose an opaque background.")

    total_frames = max(1, int(total_duration * fps))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        encoders = " and ".join(_required_encoders(codec, background))
        sys.exit(f"❌  FFmpeg not found. Install FFmpeg with {encoders}.")

    for name in _required_encoders(codec, background):
        if not _ffmpeg_has_encoder(ffmpeg, name):
            sys.exit(f"❌  FFmpeg has no {name} encoder. "
                     f"Install an FFmpeg build with {name}.")

    mov_path = None
    pipe_target = output_path
    if codec == "hevc" and use_alpha:
        mov_path = str(Path(output_path).with_name(
            Path(output_path).stem + "_transparent.mov"))
        pipe_target = mov_path

    print(f"   Encoder   : {CODEC_ENCODERS[codec]} via raw-frame pipe")
    print(f"🎬  Rendering {total_frames} frames  "
          f"({total_duration:.1f}s @ {fps} fps)…")
    print(f"   Background: {background}")

    pipe_cmd = _pipe_command(ffmpeg, codec, background, W, H, fps, pipe_target)
    err_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(pipe_cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=err_file)

    try:
        for fi in range(total_frames):
            t_s = (fi / fps) * speed
            elapsed_frac = (min(t_s / gpx_dur, 1.0) if gpx_dur > 0 else 1.0)
            state = interpolate(data, t_s)

            if avg_start is not None:
                avg_progress = min(
                    max((t_s - avg_start) / AVG_PACE_TRANSITION_S, 0.0), 1.0
                )
            else:
                avg_progress = 1.0

            frame, _ = renderer.render(state, elapsed_frac, avg_progress)
            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, ValueError):
                rc = proc.wait()
                err = _ffmpeg_error(err_file)
                sys.exit(f"❌  FFmpeg encoder stopped (exit {rc}):\n{err}")

            if fi % fps == 0:
                print(f"   {fi / total_frames * 100:5.1f}%  "
                      f"frame {fi}/{total_frames}", end="\r", flush=True)
    finally:
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass

    rc = proc.wait()
    err = _ffmpeg_error(err_file)
    err_file.close()

    if rc != 0:
        print(f"⚠️  FFmpeg encode failed:\n{err}")
        sys.exit(1)

    if codec == "hevc" and use_alpha:
        print(f"\n✅  ProRes 4444 (alpha) → {mov_path}")
        cmd_hevc = [
            ffmpeg, "-y", "-loglevel", "error", "-i", mov_path,
            "-c:v", "libx265", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuva420p10le", "-tag:v", "hvc1",
            output_path,
        ]
        res = subprocess.run(cmd_hevc, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"✅  H.265 with alpha    → {output_path}")
        else:
            Path(output_path).unlink(missing_ok=True)
            print("⚠️  H.265 alpha encode failed (needs FFmpeg with "
                  "libx265 + yuva420p10le).")
            print("   Use the .mov file for full alpha support.")
        return

    labels = {"h264": "H.264", "hevc": "H.265", "webm": "VP9 WebM"}
    print(f"\n✅  {labels[codec]} overlay saved → {output_path}")


def write_preview(renderer: FrameRenderer, data, t_s, output_path):
    state = interpolate(data, t_s)
    duration = data[-1]["elapsed_s"]
    elapsed_frac = (min(max(t_s / duration, 0.0), 1.0) if duration > 0 else 1.0)
    frame, has_alpha = renderer.render(state, elapsed_frac, 1.0)

    if has_alpha:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
        image = Image.fromarray(rgb)
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
    try:
        image.save(output_path)
    except OSError as exc:
        sys.exit(f"❌  Cannot write preview {output_path}: {exc}")
    print(f"\n✅  Preview saved → {output_path}")


# ============================================================
# CLI
# ============================================================

def _parse_colour(value: str, option: str):
    try:
        r, g, b = [int(v.strip()) for v in value.split(",")]
        if not all(0 <= c <= 255 for c in (r, g, b)):
            raise ValueError
        return (r, g, b, 255)
    except Exception:
        sys.exit(f"❌  {option} must be R,G,B integers e.g. 255,255,255")


def _resolve_size(args):
    base_w, base_h = ASPECTS[args.aspect]
    if args.width and args.height:
        return args.width, args.height
    ratio = base_w / base_h
    if args.width:
        return args.width, max(1, round(args.width / ratio))
    if args.height:
        return max(1, round(args.height * ratio)), args.height
    return base_w, base_h


def _auto_stat_mode(sport):
    if sport and any(key in sport for key in
                     ("cycl", "bik", "ride", "e-bike", "ebike")):
        return "speed"
    return "pace"


def _resolve_power(args_power, preset_power, sport):
    if args_power is not None:
        return args_power
    if preset_power is not None:
        return preset_power
    return not (sport and "run" in sport)


def _graph_has_data(data, metric):
    key = GRAPH_KEYS[metric]
    return any(d.get(key) is not None for d in data)


def build_parser():
    ap = argparse.ArgumentParser(
        description="GPX stats + map + profile graph overlay video.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--version", action="version",
                    version=f"%(prog)s {__version__}")
    ap.add_argument("input", metavar="FILE",
                    help="GPX, FIT, or TCX file (extracts stats + route)")
    ap.add_argument("--output", default=None,
                    help="output filename (default: input name with codec ending)")
    ap.add_argument("--codec", default=None, choices=["h264", "hevc", "webm"],
                    help="video codec (default: h264; hevc for transparent)")
    ap.add_argument("--preset", default="general",
                    choices=["general", "running", "cycling"],
                    help="defaults for the activity type (default: general)")
    ap.add_argument("--aspect", default="16:9",
                    choices=["16:9", "9:16", "1:1"],
                    help="canvas preset when width or height is not set")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--clip-length", type=float, default=None,
                    help="render only the first N seconds of the output video")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed multiplier (default 1.0)")
    ap.add_argument("--preview", type=float, default=None, metavar="TIME",
                    help="write one PNG frame at this activity time (s)")
    ap.add_argument("--preview-out", default=None, metavar="FILE",
                    help="preview PNG path")
    ap.add_argument("--source", default="auto",
                    choices=["auto", "footpod", "gps"],
                    help="distance, pace, and speed source (default: auto; "
                         "footpod first, GPS fallback)")
    ap.add_argument("--stat-mode", default=None, choices=["pace", "speed"],
                    help="show pace or speed (default: from preset or sport)")
    ap.add_argument("--units", default="metric",
                    choices=["metric", "imperial"],
                    help="units for text and graph (default: metric)")
    ap.add_argument("--bg-alpha", type=int, default=160)
    ap.add_argument("--position", default="top-left", choices=list(ALL_CORNERS))
    ap.add_argument("--pace-position", default="top-right",
                    choices=list(ALL_CORNERS),
                    help="corner for the pace/average pace block "
                         "(default: top-right)")
    ap.add_argument("--map-position", default="bottom-right",
                    choices=list(ALL_CORNERS))
    ap.add_argument("--map-size", type=int, default=None)
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--no-avg-pace", action="store_true",
                    help="disable the average pace/speed stat")
    ap.add_argument("--avg-pace-transition", default="slide",
                    choices=["slide", "fade"],
                    help="average stat entrance effect (default: slide)")
    ap.add_argument("--no-slope", action="store_true",
                    help="disable the slope display")
    ap.add_argument("--graph", default="elevation",
                    choices=["elevation", "speed", "pace", "hr"],
                    help="profile graph metric (default: elevation)")
    ap.add_argument("--no-graph", action="store_true",
                    help="disable the profile graph panel")
    ap.add_argument("--graph-position", default="bottom-left",
                    choices=list(ALL_CORNERS))
    ap.add_argument("--graph-width", type=int, default=None)
    ap.add_argument("--graph-height", type=int, default=None)
    ap.add_argument("--elevation-stats", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="show current elevation gain in the graph, or "
                         "totals as a stat")
    ap.add_argument("--text-color", default=None,
                    help="stat text colour as R,G,B")
    ap.add_argument("--accent-color", default=None,
                    help="accent colour as R,G,B (default: 252,82,2)")
    ap.add_argument("--font", default=None,
                    help="path to a TrueType font file")
    ap.add_argument("--font-size", type=int, default=None)
    ap.add_argument("--outline-width", type=int, default=None)
    ap.add_argument("--background", "--back", "--bg", default="transparent",
                    choices=["transparent", "greenscreen", "green", "grey",
                             "gray", "black", "white", "blue"],
                    help="canvas background (default: transparent)")
    ap.add_argument("--min-hr", type=int, default=None,
                    help="min heart rate for HR colour scaling (default: auto)")
    ap.add_argument("--max-hr", type=int, default=None,
                    help="max heart rate for HR colour scaling (default: auto)")
    ap.add_argument("--hr-color", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="colour the HR value by intensity")
    ap.add_argument("--cadence", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="show cadence if the file contains it "
                         "(off by default)")
    ap.add_argument("--power", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="show current power if the file contains it "
                         "(running hides it by default)")
    ap.add_argument("--avg-power", action=argparse.BooleanOptionalAction,
                    default=None, help="show average power if the file contains it")
    ap.add_argument("--temperature", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="show temperature if the file contains it")
    ap.add_argument("--moving-time", action=argparse.BooleanOptionalAction,
                    default=False, help="show moving time")
    ap.add_argument("--splits", action=argparse.BooleanOptionalAction,
                    default=True, help="show a banner at each km or mile")
    ap.add_argument("--progress-bar", action=argparse.BooleanOptionalAction,
                    default=True, help="show a progress bar")
    ap.add_argument("--progress-position", default="top",
                    choices=["top", "bottom", "left", "right"],
                    help="edge for the progress bar (default: top)")
    ap.add_argument("--compare", default=None, metavar="FILE",
                    help="second activity for a time delta at the same distance")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.speed <= 0:
        sys.exit("❌  --speed must be greater than 0.")
    if args.clip_length is not None and args.clip_length <= 0:
        sys.exit("❌  --clip-length must be greater than 0.")
    if args.bg_alpha < 0 or args.bg_alpha > 255:
        sys.exit("❌  --bg-alpha must be between 0 and 255.")
    if args.preview is not None and args.preview < 0:
        sys.exit("❌  --preview must be zero or greater.")
    if args.font and not Path(args.font).exists():
        sys.exit(f"❌  Font file not found: {args.font}")

    W, H = _resolve_size(args)
    scale = min(W, H) / 1080.0
    font_size = args.font_size or max(16, round(52 * scale))
    map_size = args.map_size or max(80, round(320 * scale))
    map_size = min(map_size, max(80, min(W, H) // 2))
    graph_w = args.graph_width or max(160, round(480 * scale))
    graph_h = args.graph_height or max(60, round(160 * scale))
    outline_width = (args.outline_width if args.outline_width is not None
                     else max(1, round(2 * scale)))

    if args.text_color is None:
        text_value = "0,0,0" if args.background == "white" else "255,255,255"
    else:
        text_value = args.text_color
    text_color = _parse_colour(text_value, "--text-color")
    accent_value = args.accent_color or "252,82,2"
    accent_color = _parse_colour(accent_value, "--accent-color")

    preset = PRESETS[args.preset]

    print(f"📂  Parsing activity: {args.input}")
    data, coords, has_ele = parse_gpx(args.input, source=args.source)
    if not data:
        sys.exit("❌  No activity data.")
    gpx_dur = data[-1]["elapsed_s"]
    if gpx_dur <= 0:
        sys.exit("❌  Activity duration is zero.")
    sport = data[-1].get("sport")
    source_used = data[-1].get("data_source", args.source)

    stat_mode = args.stat_mode or preset["stat_mode"] or _auto_stat_mode(sport)
    show_speed = stat_mode == "speed"
    show_hr_color = (args.hr_color if args.hr_color is not None
                     else preset["hr_color"])
    show_cadence = (args.cadence if args.cadence is not None
                    else preset["cadence"])
    show_power = _resolve_power(args.power, preset["power"], sport)
    show_avg_power = (args.avg_power if args.avg_power is not None
                      else preset["avg_power"])
    show_temperature = (args.temperature if args.temperature is not None
                        else preset["temperature"])

    auto_min, auto_max = auto_hr_range(data)
    min_hr = args.min_hr if args.min_hr is not None else auto_min
    max_hr = args.max_hr if args.max_hr is not None else auto_max

    compare_track = None
    if args.compare:
        print(f"📂  Parsing compare: {args.compare}")
        compare_data, _, _ = parse_gpx(args.compare, source=args.source)
        compare_track = CompareTrack(compare_data)

    show_map = not args.no_map and len(coords) >= 2
    if not args.no_map and not show_map:
        print("⚠️   No GPS positions — skipping mini-map.")

    show_graph = not args.no_graph
    if show_graph and not _graph_has_data(data, args.graph):
        print(f"⚠️   No {args.graph} data for the graph — skipping graph.")
        show_graph = False

    occupied_positions = {args.position}
    if show_map:
        occupied_positions.add(args.map_position)
    if show_graph:
        occupied_positions.add(args.graph_position)
    if args.pace_position in occupied_positions:
        print("⚠️   Pace position overlaps another block.")

    splits = compute_splits(data, args.units) if args.splits else []
    ascent_m, descent_m = track_totals(data)

    font_big = load_font(max(16, round(font_size * 1.12)), args.font)
    font_small = load_font(max(12, round(font_size * 0.30)), args.font)
    font_medium = load_font(max(14, round(font_size * 0.55)), args.font)

    base_color = text_color
    minimap = (MiniMap(coords, map_size, args.bg_alpha, outline_width,
                       base_color=base_color, accent_color=accent_color)
               if show_map else None)
    graph = (ProfileGraph(
        data, metric=args.graph, width=graph_w, height=graph_h,
        bg_alpha=args.bg_alpha, outline_width=outline_width,
        font_small=font_small, base_color=base_color, units=args.units,
        accent_color=accent_color, show_gain=args.elevation_stats,
    ) if show_graph else None)

    cfg = RenderConfig(
        width=W, height=H,
        font_big=font_big, font_small=font_small, font_medium=font_medium,
        stats_pos=args.position, map_pos=args.map_position,
        pace_pos=args.pace_position,
        graph_pos=args.graph_position, bg_alpha=args.bg_alpha,
        outline_width=outline_width, text_color=text_color,
        background=args.background, units=args.units, has_ele=has_ele,
        show_slope=not args.no_slope, show_avg_pace=not args.no_avg_pace,
        show_hr_color=show_hr_color,
        avg_pace_transition=args.avg_pace_transition,
        show_speed=show_speed, show_cadence=show_cadence,
        show_power=show_power, show_avg_power=show_avg_power,
        show_temperature=show_temperature,
        show_moving_time=args.moving_time, show_progress_bar=args.progress_bar,
        progress_pos=args.progress_position,
        show_splits=args.splits, show_elevation_stats=args.elevation_stats,
        sport=sport, accent_color=accent_color,
        ascent_m=ascent_m, descent_m=descent_m,
        compare=compare_track, min_hr=min_hr, max_hr=max_hr,
    )
    renderer = FrameRenderer(cfg, minimap=minimap, graph=graph)
    renderer.splits = splits

    if args.preview is not None:
        preview_path = args.preview_out or str(
            Path(args.input).with_name(Path(args.input).stem + "_preview.png")
        )
        write_preview(renderer, data, args.preview, preview_path)
        return

    codec = args.codec
    if codec is None:
        codec = "hevc" if args.background == "transparent" else "h264"
    if codec == "h264" and args.background == "transparent":
        sys.exit("❌  H.264 cannot store alpha. Use --codec hevc or "
                 "--codec webm, or choose an opaque background.")

    if args.output:
        output_path = args.output
    else:
        suffix = ".webm" if codec == "webm" else ".mp4"
        output_path = str(Path(args.input).with_suffix(suffix))

    expected_suffix = ".webm" if codec == "webm" else ".mp4"
    if Path(output_path).suffix.lower() != expected_suffix:
        corrected = str(Path(output_path).with_suffix(expected_suffix))
        print(f"⚠️   Output suffix changed to {expected_suffix} for {codec}.")
        output_path = corrected

    total_duration = (args.clip_length if args.clip_length is not None
                      else gpx_dur / args.speed)
    avg_key = "avg_speed_kmh" if show_speed else "avg_pace_min_km"
    avg_start = next((d["elapsed_s"] for d in data
                      if d.get(avg_key) is not None), None)

    print(f"   Duration  : {gpx_dur:.0f}s  ({gpx_dur/60:.1f} min)")
    print(f"   Distance  : {fmt_distance(data[-1]['distance_km'], args.units)}")
    source_text = (f"auto ({source_used})" if args.source == "auto"
                   else args.source)
    print(f"   Source    : {source_text}")
    print(f"   Sport     : {sport or 'unknown'}")
    print(f"   Preset    : {args.preset}")
    print(f"   Units     : {args.units}")
    mode_unit = (unit_labels(args.units)["speed"] if show_speed
                 else "min" + unit_labels(args.units)["pace"])
    print(f"   Stat mode : {stat_mode} ({mode_unit})")
    print(f"   Track pts : {len(coords)} with GPS")
    print(f"   Heart rate: {'yes' if min_hr is not None else 'not found'}")
    if min_hr is not None:
        print(f"   HR range  : {min_hr}-{max_hr} bpm")
    print(f"   HR colour : {'enabled' if show_hr_color else 'disabled'}")
    if has_ele:
        print(f"   Elevation : {fmt_gain(ascent_m, args.units)} up / "
              f"{fmt_gain(descent_m, args.units)} down")
    else:
        print("   Elevation : not found")
    map_text = ("disabled" if not show_map
                else f"{map_size}×{map_size}px @ {args.map_position}")
    graph_text = ("disabled" if not show_graph
                  else f"{args.graph} {graph_w}×{graph_h}px @ "
                       f"{args.graph_position}")
    print(f"   Mini-map  : {map_text}")
    print(f"   Graph     : {graph_text}")
    print(f"   Splits    : {'enabled' if args.splits else 'disabled'} "
          f"({len(splits)} total)")
    progress_text = (f"enabled ({args.progress_position})"
                     if args.progress_bar else "disabled")
    print(f"   Progress  : {progress_text}")
    print(f"   Compare   : {args.compare or 'none'}")
    print(f"   Codec     : {codec}")
    print(f"   Background: {args.background}")
    print(f"   Video     : {W}×{H} @ {args.fps} fps  speed={args.speed}×")
    if args.clip_length is not None:
        print(f"   Clip      : first {args.clip_length:.1f}s")

    write_video(
        renderer=renderer, data=data, output_path=output_path, codec=codec,
        background=args.background, W=W, H=H, fps=args.fps,
        total_duration=total_duration, speed=args.speed,
        avg_start=avg_start, gpx_dur=gpx_dur,
    )


if __name__ == "__main__":
    main()
