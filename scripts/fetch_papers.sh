#!/usr/bin/env bash
# 从 arXiv 批量下载论文 PDF 到 refs/papers/<category>/。
# 清单：refs/papers/manifest.tsv（列：category, arxiv_id, short_name, title）。
# 幂等：已存在且为合法 PDF 的文件跳过。用法：bash scripts/fetch_papers.sh [DELAY秒]
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT/refs/papers/manifest.tsv"
DEST_ROOT="$ROOT/refs/papers"
LOG="$DEST_ROOT/fetch.log"
DELAY="${1:-3}"
UA="paper-fetch/1.0 (multi_agent_spec literature review)"

[[ -f "$MANIFEST" ]] || { echo "manifest not found: $MANIFEST" >&2; exit 1; }

{
  echo "# ---- fetch run $(date +%Y-%m-%dT%H:%M:%S%z) delay=${DELAY}s ----"
} >> "$LOG"

is_pdf() { [[ -f "$1" ]] && [[ "$(head -c 4 "$1")" == "%PDF" ]]; }

ok=0; skip=0; fail=0; failed_ids=()

while IFS=$'\t' read -r category id short title; do
  [[ "$category" == "category" || -z "${id:-}" ]] && continue
  dir="$DEST_ROOT/$category"
  out="$dir/${id}-${short}.pdf"
  mkdir -p "$dir"

  if is_pdf "$out"; then
    skip=$((skip+1))
    continue
  fi

  url="https://arxiv.org/pdf/${id}"
  if curl -sS -L --retry 3 --retry-delay 2 -m 180 -A "$UA" -o "$out.part" "$url" \
     && is_pdf "$out.part"; then
    mv "$out.part" "$out"
    size=$(stat -c%s "$out")
    echo "OK   ${id}  ${size}B  ${out#$ROOT/}" | tee -a "$LOG"
    ok=$((ok+1))
  else
    rm -f "$out.part"
    echo "FAIL ${id}  ${title}" | tee -a "$LOG"
    fail=$((fail+1)); failed_ids+=("$id")
  fi
  sleep "$DELAY"
done < "$MANIFEST"

{
  echo "# ---- done ok=$ok skip=$skip fail=$fail at $(date +%Y-%m-%dT%H:%M:%S%z) ----"
  [[ ${#failed_ids[@]} -gt 0 ]] && echo "# failed: ${failed_ids[*]}"
} | tee -a "$LOG"

echo "summary: ok=$ok skip=$skip fail=$fail"
[[ $fail -eq 0 ]]