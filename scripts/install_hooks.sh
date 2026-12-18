#!/bin/sh
# Reinstall the repository git hooks from scripts/hooks/.
set -e
root=$(git rev-parse --show-toplevel)
hooks_dir=$(git rev-parse --git-path hooks)
cp "$root/scripts/hooks/commit-msg" "$hooks_dir/commit-msg"
chmod +x "$hooks_dir/commit-msg"
echo "Installed commit-msg hook into $hooks_dir"
