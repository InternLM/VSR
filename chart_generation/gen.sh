#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python setup_fonts.py

export VSR_GEN_NUM="${VSR_GEN_NUM:-50}"

scripts=(
  gen_barh_1.py
  gen_barh_n.py
  gen_barv_1.py
  gen_barv_n.py
  gen_barv_stack.py
  gen_line_1.py
  gen_line_n.py
  gen_scatter_1.py
  gen_scatter_n.py
)

for script in "${scripts[@]}"; do
  python "$script"
done
