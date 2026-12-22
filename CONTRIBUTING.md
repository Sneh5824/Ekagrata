# Contributing

Contributions are welcome. Keep changes focused, document assumptions, and add tests for behaviour changes.

## Development setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check .
uv run pytest -q
```

Run the test suite before opening a pull request. GitHub Actions runs the same lint and test commands on pushes
and pull requests.

## Where to contribute

- **IMU drivers:** add a source/driver module that converts device packets into documented timestamps and
  orientation/measurement types. Keep hardware-specific parsing separate from the core math. Document units,
  coordinate frame, quaternion ordering, timestamp source, calibration assumptions and packet-loss behaviour.
- **Time alignment:** use the shared timebase conventions. Do not silently mix ESP32 microseconds, host
  nanoseconds and video presentation timestamps.
- **Joint angles:** extend `ekagrata/kinematics/angles.py` only with explicit frame and sign conventions.
  State which degrees of freedom are observable from each input source; use NaN and quality flags where a
  quantity cannot be inferred.
- **Quaternion utilities:** keep quaternion ordering as `[w, x, y, z]` and add edge-case tests for new operations.

## Pull requests

1. Explain the problem and the proposed change.
2. Include or update tests for normal, boundary and invalid inputs.
3. Run Ruff and pytest locally.
4. Do not commit athlete recordings, raw videos, model binaries, generated Parquet files or Blender binaries.
5. For synthetic examples, label simulated data clearly and avoid including identifying or private athlete data.

For larger changes, open an issue first to discuss the interface and coordinate-frame implications.
