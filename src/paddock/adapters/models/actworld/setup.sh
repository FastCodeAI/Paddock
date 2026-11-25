#!/usr/bin/env bash
# Set up ActWorld-JEPA.
#
#   paddock setup --model actworld
#
# ActWorld-JEPA runs in Drive-JEPA's environment: its navsim_v2/ is Drive-JEPA's
# with the ActWorld agent added, and its three selectors are scikit-learn models
# (random forests, a PCA, a scaler) saved with joblib, both pinned there already
# (scikit-learn 1.2.2, as ActWorld's requirements.txt pins). So nothing is
# built here: build Drive-JEPA's environment once
# (src/paddock/adapters/models/drivejepa/setup.sh) and point this model at it:
#
#   [models.actworld]
#   venv = "/wherever/drivejepa's/env/is"
#
# What this script does is fetch the authors' weights and selectors into
# {weights}/actworld/ and check them against the sizes and sha256 values of
# their release (docs/models/actworld.md lists them), the same check upstream's
# tools/verify_main_artifacts.py makes. It needs `hf` (huggingface_hub) on PATH;
# the repository is public.
#
# The selectors are pickles: loading one runs code from the authors' release.
# The digests below are the files that were read and checked before first use.

set -euo pipefail
: "${PADDOCK_WEIGHTS:?run via 'paddock setup --model actworld', which sets PADDOCK_WEIGHTS}"
: "${PADDOCK_VENV:?run via 'paddock setup --model actworld', which sets PADDOCK_VENV}"

# The environment is Drive-JEPA's, built by its setup.sh; refuse to go on
# without it, and without the two packages the selectors are saved with.
if ! "${PADDOCK_VENV}/bin/python" -c "import joblib, sklearn; assert sklearn.__version__ == '1.2.2'"; then
  echo "${PADDOCK_VENV} is not Drive-JEPA's environment with scikit-learn 1.2.2 and joblib." >&2
  echo "Build it with src/paddock/adapters/models/drivejepa/setup.sh, or point [models.actworld] venv at it." >&2
  exit 1
fi

dest="${PADDOCK_WEIGHTS}/actworld"
mkdir -p "${dest}"

declare -A SHA256=(
  [actworld_navsim_v2.ckpt]=10f8652dde2e7b1d8b3899a63d7a4dfb0d96c5dc5afa9cd2a5face3dc065d319
  [factor005.pkl]=c7fc59cce723c466258786b37cef24f9690c6f0d65062dc2b6938d87dbfc55bd
  [strict_variant_selector.pkl]=57952fda90142b2ac037318ead0bd0c6a32a2d388ddebdb33e8deae53fa82526
  [multicomponent_gate_selector.pkl]=4fdb2757bde6b29eb3a893168c4c0d7f14834709d6759ab407332aaf9484fc55
)

missing=()
for name in "${!SHA256[@]}"; do
  [ -f "${dest}/${name}" ] || missing+=("${name}")
done
if [ "${#missing[@]}" -gt 0 ]; then
  hf download shengkaizhang/ActWorld-JEPA "${missing[@]}" --local-dir "${dest}"
fi

for name in "${!SHA256[@]}"; do
  echo "${SHA256[$name]}  ${dest}/${name}" | sha256sum --check --quiet
done

echo
echo "done. Verify with: paddock verify --model actworld"
