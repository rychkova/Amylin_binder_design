#!/usr/bin/env bash
# Run once after creating the med_chem conda environment.
# Adds the dl_binder_design AF2 package directory to the env's site-packages
# so that `import alphafold` resolves to the modified fork used by this project.
#
# Usage:
#   conda activate med_chem
#   bash envs/setup_med_chem.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
AF2_PKG_DIR="$(cd "${PROJECT_ROOT}/../dl_binder_design/af2_initial_guess" && pwd)"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "ERROR: med_chem conda environment is not active. Run: conda activate med_chem"
  exit 1
fi

if [[ "$(basename "${CONDA_PREFIX}")" != "med_chem" ]]; then
  echo "ERROR: Expected active env to be 'med_chem', got '$(basename "${CONDA_PREFIX}")'."
  exit 1
fi

# Locate site-packages inside the active env
SITE_PKG=$(python -c "import site; print(site.getsitepackages()[0])")
PTH_FILE="${SITE_PKG}/dl_binder_design_af2.pth"

echo "Writing path file: ${PTH_FILE}"
echo "${AF2_PKG_DIR}" > "${PTH_FILE}"

# Also add the project root so that `from src.af2_initial_guess import ...` works
PROJECT_PTH="${SITE_PKG}/amylin_binder_design.pth"
echo "Writing path file: ${PROJECT_PTH}"
echo "${PROJECT_ROOT}" > "${PROJECT_PTH}"

echo ""
echo "Done. Verify with:"
echo "  python -c 'import alphafold; print(alphafold.__file__)'"
echo "  python -c 'from src.af2_initial_guess import load_pdb_as_initial_guess; print(\"OK\")'"
