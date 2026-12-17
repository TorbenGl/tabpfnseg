#!/usr/bin/env bash
# Ablation copy of the official SegPFN code with a different context cap (their default: 1,024 rows per TabPFN
# context, src/segpfn/tables.py: `budget = min(len(y), 1024)`). Only that one line changes; weights are linked.
#   bash scripts/make_segpfn_variant.sh all      -> external/SegPFN_ctxall  (no cap: all support patches)
#   bash scripts/make_segpfn_variant.sh 8192     -> external/SegPFN_ctx8192
# Question it answers: is "more context rows" a trivial extension of SegPFN, i.e. does SegPFN scale with shots too
# once the cap is lifted? Used only as a baseline variant; SegPFN's code is not copied into this repo.
set -euo pipefail
cd "$(dirname "$0")/.."
N=$1; CAP=$N; [ "$N" = all ] && CAP=100000000
SRC=external/SegPFN; DST=external/SegPFN_ctx$N
[ -d "$DST" ] && { echo "$DST exists"; exit 0; }
TMP=$(mktemp -d "external/.SegPFN_ctx$N.XXXX")   # build aside, then one atomic rename (no half-built copies)
for f in "$SRC"/*; do
  b=$(basename "$f"); if [ "$b" = weights ]; then ln -s "$(realpath "$f")" "$TMP/weights"; else cp -r "$f" "$TMP/"; fi
done
T=$TMP/src/segpfn/tables.py
n=$(grep -c "budget = min(len(y), 1024)" "$T" || true)
[ "$n" = 1 ] || { echo "expected exactly one cap line in $T, found $n - SegPFN code changed?"; exit 1; }
sed -i "s/budget = min(len(y), 1024)/budget = min(len(y), $CAP)  # ABLATION (tabpfnseg): cap 1024 -> $N/" "$T"
diff <(sed -n '30,45p' "$SRC/src/segpfn/tables.py") <(sed -n '30,45p' "$T") || true
mv -T "$TMP" "$DST" 2>/dev/null || { rm -rf "$TMP"; echo "$DST was created meanwhile"; exit 0; }
echo "created $DST"
