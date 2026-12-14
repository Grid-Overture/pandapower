#!/usr/bin/env bash
# The local check of a change: pandapower's short-circuit tests. Its exit code is the verdict,
# and it changes no tracked file.
#
# Usage: scripts/check.sh
#
# pandapower's whole suite runs in the fork's GitHub CI, which is the merge gate; this check is
# what a development agent runs before opening its pull request. Run scripts/worktree-setup.sh
# first.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

.venv/bin/python -m pytest pandapower/test/shortcircuit -q -p no:cacheprovider
