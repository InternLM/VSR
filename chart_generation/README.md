# Chart Generation

This folder contains the template-based chart synthesis code used in VSR.

## Contents

- `common.py`: shared sampling, layout, rendering, and metadata helpers.
- `words.txt`: the word bank used to diversify chart titles, labels, and text.
- `gen_*.py`: nine chart generators.
- `setup_fonts.py`: downloads the font bundle required by the generators.
- `gen.sh`: runs all generators in sequence.
- `outputs/`: generated samples, grouped by template and seed.

## Quick Start

```bash
cd chart_generation
python setup_fonts.py
bash gen.sh
```

By default, each generator writes 50 samples. To change that, override `VSR_GEN_NUM`:

```bash
VSR_GEN_NUM=200 bash gen.sh
```

To make a run reproducible, set `VSR_SEED` before launching a generator.

## Template Catalog

| Script | Chart type |
| --- | --- |
| `gen_barh_1.py` | Single horizontal bar chart |
| `gen_barh_n.py` | Multi-series horizontal bar chart |
| `gen_barv_1.py` | Single vertical bar chart |
| `gen_barv_n.py` | Multi-series vertical bar chart |
| `gen_barv_stack.py` | Stacked vertical bar chart |
| `gen_line_1.py` | Single line chart |
| `gen_line_n.py` | Multi-series line chart |
| `gen_scatter_1.py` | Single scatter plot |
| `gen_scatter_n.py` | Multi-series scatter plot |

## Output Layout

Each run writes to:

`chart_generation/outputs/<script_name>/seed_<seed>/`

Inside that run directory:

- `images/`: rendered PNG files
- `annotations.json`: per-sample metadata and coordinates
- `manifest.json`: run summary, seed, sample count, and font list

You can redirect the output root with `VSR_OUTPUT_ROOT`.

## Sampling Design

The generators are template-based, not model-based. The goal is high diversity without breaking chart validity.

- Layout, font, DPI, legend placement, markers, and hatching are randomized within safe ranges.
- Data families vary by chart type and include trends, oscillations, random walks, spikes, piecewise shapes, clustered scatter, and stacked compositions.
- Color generation uses a hybrid mix of palette families, series color modes, and a controlled random tail so large-scale outputs do not collapse to a few repeated hues.
- Readability constraints are enforced inside the generators, so invalid overlaps are handled at generation time rather than by an external filter model.

## Fonts

`setup_fonts.py` downloads and caches the required font bundle into `chart_generation/assets/fonts/`.

Use `--force` to re-download:

```bash
python setup_fonts.py --force
```

## Environment Variables

- `VSR_SEED`: fixed seed for reproducible generation.
- `VSR_GEN_NUM`: sample count per script. Default is `50` in `gen.sh` and the generators.
- `VSR_OUTPUT_ROOT`: redirect the output root directory.

## Notes

- The generators are designed for large-scale synthesis, so some samples intentionally explore uncommon combinations.
- Generated outputs are ignored by default and can be safely removed between runs.
