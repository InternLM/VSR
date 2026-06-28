# Data Pipeline

This folder keeps the open-source packaging pipeline compact and explicit.

The released data is built in two steps:

1. Resize each chart to a fixed square canvas and remap the pixel coordinates.
2. Render the anchors back onto the resized chart to produce the final parsing view.

## Scripts

- [`resize_and_remap.py`](./resize_and_remap.py): resize charts and remap chart pixel coordinates.
- [`render_anchors.py`](./render_anchors.py): draw the pixel anchors back onto the resized chart.

## Input

Default input is `../chart_generation/outputs/`, where each run already contains `annotations.json`.

You can point the scripts at another directory with `--input-root`.

## Final Fields

The final manifest keeps the parts used by the open-source release:

- `resized_image`
- `rendered_image`
- `chart_coords`
- `pixel_coords`
- `chart_json`

## Output

By default the scripts write to `data_pipeline/outputs/`:

- `resized.json`
- `final.json`
- `images/resized/...`
- `images/rendered/...`

The resize canvas side is controlled by `--target-side` and defaults to `1036`.

## Example

```bash
python resize_and_remap.py
python render_anchors.py
```
