#!/usr/bin/env bash
# GEAR infinite roaming demo. Every flag is forwarded to inference_roaming.py, e.g.
#
#   bash run_demo.sh \
#       --data_dir data/demo \
#       --scene_dir suzhou-classical-garden-pavilion \
#       --max_chunk -1 \
#       --checkpoint_dir models_weight \
#       --output_dir outputs/demo/ \
#       --gpu_ids 0 1 2 3 4 5 6 7 \
#       --guidance_scale 5.0 \
#       --shift 5.0 \
#       --num_inference_steps 50 \
#       --use_invisible_octree
#
# Pass --scene_dir "*" (quoted) to run every scene under --data_dir. Results land in
# {output_dir}/{scene}/; rerunning the same command resumes from the last finished chunk.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONPATH="${PWD}:${PWD}/extra_modules/Depth-Anything-3/src${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false

python -u inference_roaming.py "$@"
