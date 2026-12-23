#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ERRORS=0
fail() { printf 'ERROR: %s\n' "$1" >&2; ERRORS=$((ERRORS + 1)); }

# Check docs YAML frontmatter
REQUIRED_KEYS=(title description status owner updated tags source_of_truth_for)
for doc in "$ROOT_DIR"/docs/*.md; do
  rel="${doc#"$ROOT_DIR"/}"
  [ "$(head -n 1 "$doc")" = "---" ] || { fail "$rel missing YAML frontmatter"; continue; }
  fm="$(awk 'NR==1{next} /^---$/{exit} {print}' "$doc")"
  for key in "${REQUIRED_KEYS[@]}"; do
    printf '%s\n' "$fm" | grep -qE "^${key}:[[:space:]]*.+" || fail "$rel missing key: $key"
  done
done

# Check verify script & any new scripts
for script in "$ROOT_DIR"/scripts/*.sh; do
  [ -x "$script" ] || fail "${script#"$ROOT_DIR"/} is not executable"
  bash -n "$script" || fail "${script#"$ROOT_DIR"/} failed bash -n"
done

# Syntax-check first-party Python packages and tests
python3 -m compileall -q \
  "$ROOT_DIR/lip_reader_core" \
  "$ROOT_DIR/tests" \
  "$ROOT_DIR/lip_reader_ai" \
  "$ROOT_DIR/cam_app" \
  "$ROOT_DIR/cam_app2" \
  "$ROOT_DIR/flex" \
  "$ROOT_DIR/streams" \
  "$ROOT_DIR/menus" \
  "$ROOT_DIR/search" \
  "$ROOT_DIR/home" \
  "$ROOT_DIR/lip-reader-website" || fail "Python compileall failed"

# Check root setup script syntax
sh -n "$ROOT_DIR/setup.sh" || fail "setup.sh failed sh -n"

[ "$ERRORS" -eq 0 ] || exit 1
printf 'OK: verified Enhanced-Lip-Reading docs, scripts, and Python core.\n'
