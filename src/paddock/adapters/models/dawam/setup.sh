#!/usr/bin/env bash
# DA-WAM's environment is not built here, on purpose.
#
# It needs Python 3.9 with torch, mmcv-full 1.7.2 and the nuPlan devkit, all
# built for the site's GPU (sm_120 on a Blackwell card needs torch 2.7+/cu128 and
# an mmcv compiled against it; upstream's own pins do not run there). The env a
# site trained DA-WAM with is the one to run it with, so name it in paddock.toml:
#
#   [models.dawam]
#   venv = "/wherever/the/dawam/env/is"
#
# What that env must hold: upstream's navsim_v1 requirements (da-wam @ 2a97caf,
# navsim_v1/requirements.txt), installed with navsim_v1 editable, and hydra-core.
# V-JEPA 2.1's model code comes from the vjepa2 repo through PYTHONPATH
# (model.yaml), not from the env.
#
# Weights, under the site's weights root:
#   DA-WAM/navsim_final.ckpt   hf LeapWM DA-WAM release, checkpoints/navsim_final.ckpt
#   DA-WAM/vjepa2_1_vitl.pt    V-JEPA 2.1 ViT-L, as da-wam's README fetches it
set -euo pipefail
: "${PADDOCK_REPO:?run via 'paddock setup --model dawam', which sets PADDOCK_REPO}"
: "${PADDOCK_VENV:?run via 'paddock setup --model dawam', which sets PADDOCK_VENV}"
if [ ! -x "${PADDOCK_VENV}/bin/python" ]; then
  echo "no interpreter at ${PADDOCK_VENV}: set [models.dawam] venv in paddock.toml (see this file)" >&2
  exit 1
fi
"${PADDOCK_VENV}/bin/python" -c "import torch, mmcv, nuplan, hydra; print('dawam env ok:', torch.__version__)"
