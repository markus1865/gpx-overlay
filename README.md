# GPX Overlay

[![CI](https://github.com/markus1865/gpx-overlay/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/markus1865/gpx-overlay/actions/workflows/ci.yml)

GPX Overlay makes a video overlay from a GPS activity file. The overlay shows
live activity statistics, a mini-map, and a profile graph. Use it as a
transparent layer over cycling or running footage.

The script reads GPX, FIT, and TCX files. It writes an H.264 MP4 by default. It
can also write H.265/HEVC MP4, VP9 WebM, and ProRes 4444 MOV files. Use a
transparent background to get an alpha channel.

## Examples

Both images below show real output from the script, placed over a sample photo.
The activity data is synthetic.

![Cycling overlay in speed mode: time, distance, slope, heart rate, speed, average speed, mini-map, and elevation graph](docs/example-cycling.jpg)

*Speed mode on a cycling example.*

![Running overlay in pace mode: time, distance, slope, heart rate, pace, average pace, mini-map, and elevation graph](docs/example-running.jpg)

*Pace mode on a running example.*

### Image credits

1. The cycling photo is "2017-08-12 Anthony Fernando-Road Cycling-2988" by
   2017 Canada Summer Games. It is licensed under
   [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), via
   [Wikimedia Commons](https://commons.wikimedia.org/w/index.php?curid=65799850).
   The photo is cropped and resized.
2. The trail photo is "Muddy Branch Greenway Trail" by G. Edward Johnson. It is
   licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
   via [Wikimedia Commons](https://commons.wikimedia.org/w/index.php?curid=94949711).
   The photo is cropped and resized.

## Features

1. Elapsed time and optional moving time.
2. Distance in kilometres or miles. Footpod data is used first when present,
   with GPS as fallback.
3. Pace in minutes per kilometre or mile, or speed in kilometres or miles per
   hour. The FIT, GPX, or TCX sport selects the default.
4. Heart rate, if the file contains it. The colour range is automatic.
5. Slope or gradient in percent, if the file contains elevation data.
6. Cadence, power, average power, and temperature, if the file contains them.
   Cadence is off by default. Running hides power by default.
7. Average pace or average speed, with a slide or fade entrance. The average
   excludes stops.
8. A mini-map of the full track. It shows the start point, a checkered finish
   marker, and a moving position dot.
9. A profile graph for elevation, speed, pace, or heart rate. The elevation
   graph shows the current elevation gain; other graphs show final ascent and
   descent as a stat.
10. A split banner at each kilometre or mile, and a progress bar on any edge.
11. A compare mode. Load a second activity and show the time delta at the same
    distance.
12. Layout presets for running and cycling, and 16:9, 9:16, and 1:1 canvases.
13. A single-frame preview mode for fast layout checks.
14. Optional heart-rate colour scaling from white to red.
15. A solid text outline for readability on any background.
16. A transparent, green-screen, blue, black, or white canvas.

## Requirements

1. Python 3.9 or later.
2. The Python packages `gpxpy`, `pillow`, `numpy`, and
   `opencv-python-headless`. Install `fitparse` to read FIT files. TCX files
   need no extra package.
3. FFmpeg with `libx264`. H.265 needs `libx265`. WebM needs `libvpx-vp9`.
   Transparent ProRes needs `prores_ks`.
4. A bold TrueType font. The script tries DejaVu Sans Bold, Liberation Sans
   Bold, FreeSans Bold, Noto Sans Bold, and Arial Bold. If it finds no font, it
   asks fontconfig for a bold sans-serif face. Use `--font` to set a font file.

## Install

Install the dependencies:

```bash
pip install gpxpy pillow numpy opencv-python-headless
pip install fitparse
```

Check that FFmpeg has the encoders:

```bash
ffmpeg -hide_banner -encoders | grep -E 'libx264|libx265|libvpx-vp9|prores_ks'
```

## Usage

```bash
python gpx_overlay.py activity.gpx
python gpx_overlay.py activity.fit --stat-mode speed
python gpx_overlay.py training.tcx --preset cycling
python gpx_overlay.py ride.gpx --background greenscreen --output ride_overlay.mp4
python gpx_overlay.py ride.gpx --preview 300 --preview-out frame.png
```

You can also run it as a module:

```bash
python -m gpx_overlay activity.gpx
```

The file name is importable. Other Python scripts can use the functions.
`parse_gpx` reads all three formats:

```python
from gpx_overlay import parse_gpx

data, coords, has_ele = parse_gpx("activity.gpx")
```

The default output name is the input name with an `.mp4` ending. For example,
`ride.gpx` becomes `ride.mp4`. Use `--codec webm` to get a `.webm` file.

The default background is `transparent`. In this mode the script uses H.265
because H.264 cannot store alpha. It writes two files:

1. `activity.mp4` with H.265 and an alpha channel, if FFmpeg supports it.
2. `activity_transparent.mov` with ProRes 4444 and an alpha channel.

Use `--codec webm` for a smaller transparent file for web players. Use
`--codec h264` with an opaque background for the best compatibility.

### Common examples

```bash
# Running layout, imperial units, split banners, and moving time
python gpx_overlay.py run.gpx --preset running --units imperial --moving-time

# Cycling layout with speed, power, and average power
python gpx_overlay.py ride.fit --preset cycling

# Force GPS or footpod data
python gpx_overlay.py ride.fit --source gps
python gpx_overlay.py ride.fit --source footpod

# Vertical video, heart-rate graph, and a compare file
python gpx_overlay.py ride.gpx --aspect 9:16 --graph hr --compare last_ride.gpx

# Fast layout check without a full render
python gpx_overlay.py ride.gpx --preview 120 --preview-out layout.png
```

### Demo files

The `examples/` directory contains three synthetic demo files and one real FIT
file. The GPX, FIT, and TCX files contain the same synthetic ride. Use them to
test the script:

```bash
python gpx_overlay.py examples/demo.gpx --clip-length 10
python gpx_overlay.py examples/demo.fit --stat-mode speed
python gpx_overlay.py examples/demo.tcx --preset cycling
```

The data in `demo.gpx`, `demo.fit`, and `demo.tcx` is synthetic. It does not
come from a real activity.

The file `examples/2026-09-12-dagersheim-waldlauf.fit` is a real 10 km run.
The automatic tests use it to check elevation totals, footpod distance, power,
and data source handling.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `FILE` | required | GPX, FIT, or TCX input file. |
| `--output PATH` | input name with codec ending | Output path. |
| `--codec {h264,hevc,webm}` | `h264` | Video codec. Transparent mode uses `hevc` when the codec is not set. |
| `--preset {general,running,cycling}` | `general` | Defaults for the activity type. |
| `--aspect {16:9,9:16,1:1}` | `16:9` | Canvas preset when width and height are not set. Text scales with the canvas. |
| `--width PX` | from aspect | Video width. |
| `--height PX` | from aspect | Video height. |
| `--fps N` | `30` | Frames per second. |
| `--clip-length SECONDS` | full activity | Render only the first N seconds of the output video. |
| `--speed FACTOR` | `1.0` | Playback speed. `2.0` halves the video duration. |
| `--preview TIME` | off | Write one PNG frame at this activity time. |
| `--preview-out PATH` | input name with `_preview.png` | Preview PNG path. |
| `--source {auto,footpod,gps}` | `auto` | Data source for distance, pace, and speed. Auto uses footpod data when present, then GPS. |
| `--stat-mode {pace,speed}` | preset or sport | Show pace or speed. |
| `--units {metric,imperial}` | `metric` | Units for text and graph. |
| `--bg-alpha N` | `160` | Opacity of the statistic panel, from 0 to 255. |
| `--position CORNER` | `top-left` | Corner for the statistic panel. |
| `--pace-position CORNER` | `top-right` | Corner for the pace and average pace block. |
| `--map-position CORNER` | `bottom-right` | Corner for the mini-map. |
| `--map-size PX` | scaled from canvas | Side length of the mini-map. |
| `--no-map` | off | Hide the mini-map. |
| `--no-avg-pace` | off | Hide the average pace or average speed. |
| `--avg-pace-transition {slide,fade}` | `slide` | Entrance effect for the average value. |
| `--no-slope` | off | Hide the slope, even if elevation data is present. |
| `--graph {elevation,speed,pace,hr}` | `elevation` | Profile graph metric. |
| `--no-graph` | off | Hide the profile graph. |
| `--graph-position CORNER` | `bottom-left` | Corner for the profile graph. |
| `--graph-width PX` | scaled from canvas | Graph width. |
| `--graph-height PX` | scaled from canvas | Graph height. |
| `--elevation-stats`, `--no-elevation-stats` | enabled | Show elevation gain. The elevation graph shows the current gain; other graphs show final ascent and descent as an ELEV stat. |
| `--text-color R,G,B` | white | Statistic text colour. The default is black on a white background. |
| `--accent-color R,G,B` | `252,82,2` | Accent colour for the track, playhead, banner, and progress bar. |
| `--font PATH` | auto | TrueType font file. |
| `--font-size PX` | scaled from canvas | Base font size. |
| `--outline-width PX` | scaled from canvas | Text outline thickness. |
| `--background MODE` | `transparent` | Canvas background. The aliases are `--back` and `--bg`. |
| `--min-hr BPM` | automatic | Lowest heart rate for colour scaling. |
| `--max-hr BPM` | automatic | Highest heart rate for colour scaling. |
| `--hr-color`, `--no-hr-color` | preset | Colour the heart rate from white to red by intensity. |
| `--cadence`, `--no-cadence` | off | Show cadence if the file contains it. |
| `--power`, `--no-power` | preset | Show current power if the file contains it. Running hides it by default. |
| `--avg-power`, `--no-avg-power` | preset | Show average power if the file contains it. The cycling preset enables it. |
| `--temperature`, `--no-temperature` | off | Show temperature if the file contains it. |
| `--moving-time`, `--no-moving-time` | off | Show moving time as a stat. The average always excludes stops. |
| `--splits`, `--no-splits` | enabled | Show a banner at each kilometre or mile. |
| `--progress-bar`, `--no-progress-bar` | enabled | Show a progress bar. |
| `--progress-position {top,bottom,left,right}` | `top` | Edge for the progress bar. |
| `--compare PATH` | off | Second activity for a time delta at the same distance. |

Corner values are `top-left`, `top-right`, `bottom-left`, and `bottom-right`.

## Background modes

| Mode | Output |
| --- | --- |
| `transparent` | H.265 MP4 with alpha and ProRes 4444 MOV with alpha. With `--codec webm`, a VP9 WebM with alpha. |
| `greenscreen` | Opaque video with pure green `(0,255,0)`. |
| `blue` | Opaque video with a solid blue background. |
| `black` | Opaque video with a black background. |
| `white` | Opaque video with a white background. The text becomes black. |

## Combine with source footage

```bash
ffmpeg -i source_video.mp4 -i overlay.mp4 \
       -filter_complex "[0:v][1:v]overlay=0:0" \
       -c:v libx264 -crf 18 final_output.mp4
```

For an alpha channel, use the ProRes file as the second input:

```bash
ffmpeg -i source_video.mp4 -i overlay_transparent.mov \
       -filter_complex "[0:v][1:v]overlay=0:0" \
       -c:v libx265 -crf 18 final_output.mp4
```

## Tests

Run the automatic tests:

```bash
python -m unittest discover -s tests -v
```

The tests include a reference-frame check. To make a new reference image after
an intended visual change, run:

```bash
python - <<'PY'
import sys
sys.path.insert(0, "tests")
from test_gpx_overlay import build_reference_frame, REFERENCE_FRAME
from PIL import Image
import numpy as np
frame, _ = build_reference_frame()
Image.fromarray(np.asarray(frame)).save(REFERENCE_FRAME)
PY
```

The GitHub Actions workflow runs these tests on Python 3.9 to 3.13 and a smoke
test on the demo files for every push and pull request. The workflow job `test`
collects both results. The `test` check must pass before a merge.

## Contributing

1. Read [CONTRIBUTING.md](CONTRIBUTING.md).
2. Open a pull request against `main`. The `test` check must pass.
3. The repository owner can push directly to `main`.
4. Report a security problem in private. Read [SECURITY.md](.github/SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
