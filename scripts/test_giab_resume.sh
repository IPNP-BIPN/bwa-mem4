#!/usr/bin/env bash
# Run with bash scripts/test_giab_resume.sh. Stop when the oracle sends no input.
set -euo pipefail
tmp=$(mktemp -d "${TMPDIR:-/tmp}/giab-resume.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
tmp=$(CDPATH= cd -- "$tmp" && pwd -P)
export PATH="$tmp:$PATH" OUT="$tmp/out" THREADS=1 MEM4=echo ORACLE=false
export REF=ref R1=r1 R2=r2 TRUTH_VCF=truth TRUTH_BED=bed

# Stamp each output with the attempt that created it, even on index failure.
cat > "$tmp/samtools" <<'STUB'
#!/usr/bin/env bash
set -eu
case "$1" in
  sort) read -r record || exit 43
        echo "$ATTEMPT" > "$OUT/mem4.bam" ;;
  index) echo "$ATTEMPT" > "$OUT/mem4.bam.bai"
         if [ "$ATTEMPT" = first ]; then exit 42; fi ;;
  *) exit 99 ;;
esac
STUB
chmod +x "$tmp/samtools"

gate() {
  local status=0
  ATTEMPT="$1" bash "$(dirname -- "$0")/giab_happy.sh" || status=$?
  [ "$status" = "$2" ] || { echo "Expected exit $2, got $status" >&2; exit 1; }
  [ "$(cat "$OUT/mem4.bam")" = "$3" ]
  [ "$(cat "$OUT/mem4.bam.bai")" = "$3" ]
}

RESUME=0 gate first 42 first
[ ! -e "$OUT/mem4.bam.done" ]
RESUME=1 gate retry 43 retry
[ -f "$OUT/mem4.bam.done" ]
RESUME=1 gate reuse 43 retry
