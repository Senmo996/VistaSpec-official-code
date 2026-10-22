#!/usr/bin/env bash
set -euo pipefail
set -o noclobber
RUN_TAG="${1:?RUN_TAG required}"
STATUS_FILE="${2:?STATUS_FILE required}"
shift 2
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "$(dirname "$STATUS_FILE")"
if [[ -e "$STATUS_FILE" || -L "$STATUS_FILE" ]]; then
  echo "Refusing to overwrite status: $STATUS_FILE" >&2
  exit 1
fi
finish() {
  local exit_code=$?
  trap - EXIT
  printf 'exit_code=%s\nfinished_at=%s\n' "$exit_code" "$(date +%Y-%m-%dT%H:%M:%S%z)" > "$STATUS_FILE"
  exit "$exit_code"
}
trap finish EXIT
printf 'started_at=%s\nrun_tag=%s\nstatus_file=%s\n' "$(date +%Y-%m-%dT%H:%M:%S%z)" "$RUN_TAG" "$STATUS_FILE"
printf 'command='
printf '%q ' "$@"
printf '\n'
"$@"
