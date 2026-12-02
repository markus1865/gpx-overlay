# Contributing

Thank you for your help. This project is small. Keep each change focused.

## Before you start

1. Install the dependencies. See [README.md](README.md).
2. Check that FFmpeg has the `libx264` encoder. The other codecs need
   `libx265`, `libvpx-vp9`, or `prores_ks`.
3. Open an issue before you start a large change.

## Run the tests

Run the automatic tests:

```bash
python -m unittest discover -s tests -v
```

The tests include a reference-frame check. Regenerate the reference image only
after an intended visual change. The command is in [README.md](README.md).

## Run the demo files

The `examples/` directory contains a synthetic GPX file, a synthetic FIT file,
and a synthetic TCX file. Run all three files after your change:

```bash
python gpx_overlay.py examples/demo.gpx --output /tmp/demo-gpx.mp4 --clip-length 10
python gpx_overlay.py examples/demo.fit --output /tmp/demo-fit.mp4 --stat-mode speed
python gpx_overlay.py examples/demo.tcx --output /tmp/demo-tcx.mp4 --preset cycling
```

Render one preview frame to check the layout:

```bash
python gpx_overlay.py examples/demo.gpx --preview 300 --preview-out /tmp/demo-preview.png
```

Check the messages in the terminal. Check that the output files exist.

The `examples/` directory also has a real FIT file,
`2026-09-12-dagersheim-waldlauf.fit`. The automatic tests use it to check
elevation totals, footpod distance, power, and data source handling.

## Make a pull request

1. Fork the repository and create a branch.
2. Make your change.
3. Run the automatic tests, the three demo commands, and the preview command.
4. Fill in the pull request template. Say which tests you ran and the result.
5. Wait for the `test` check. It must pass before merge.

The repository owner can push directly to `main`. Other contributors use a
pull request.

## Review

1. A pull request needs one approval.
2. The `test` check must pass.
3. Resolve each review thread.
4. The repository owner can bypass these rules.

## Security

Do not open a public issue for a security problem. Read
[SECURITY.md](.github/SECURITY.md).

## Style

1. Use short sentences in text.
2. Keep the code style of `gpx_overlay.py`.
3. Do not add a dependency unless the change needs it.
4. Update `README.md` when you change an option or the output.
