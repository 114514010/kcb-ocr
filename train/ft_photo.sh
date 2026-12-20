#!/bin/sh
# 自动流水线（带纸感增广+长度惩罚）：先等现有训练进程收尾，再每 CHUNK 步测一次真实 35 格，
# 不涨就退，连续 MAXC 块不涨自停。第 7 轮折痕增广就用的本脚本。
set -u
cd "${KCB_HOME:-$HOME/kcb-ocr}" || exit 1
OUT=${OUT:-ctc_photo}
SRC=${SRC:-ctc_augft/best.weights.h5}
NPZ=${NPZ:-data_24k_photo.npz}
CHUNK=${CHUNK:-60}; MAXC=${MAXC:-6}; LR=${LR:-3e-5}
EXTRA="--paper-aug 0.3 --len-pen 0.02"
LOG=ft_photo.log
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; echo "[$(date '+%F %T')] $*"; }
ev()  { python3 ctc_eval.py --ckpt "$1" --dir real35/cells_v2 --quiet 2>/dev/null; }
evh() { python3 eval_npz.py "$1" "${HOLD_NPZ:-photo_hold.npz}" charset.txt 2>/dev/null | grep -E '^\[' | sed 's/.*全对/heldout 全对/'; }

say "等现有训练进程收尾…"
while pgrep -f '^python3 train.py' >/dev/null 2>&1; do sleep 10; done
say "场地空了，开始"

rm -rf "$OUT"; mkdir -p "$OUT"
cp "$SRC" "$OUT/base.weights.h5"
R0=$(ev "$OUT/base.weights.h5"); H0=$(evh "$OUT/base.weights.h5")
BEST=$(echo "$R0" | grep -o '全对 *[0-9]*' | grep -o '[0-9]*' | head -1)
BESTF=$OUT/base.weights.h5
say "起点 $(basename "$SRC")  $R0  $H0"
say "池 $NPZ  lr $LR  每块 $CHUNK 步  最多 $MAXC 块  增广:$EXTRA"
NOC=0; k=1
while [ $k -le $MAXC ]; do
  if [ $k -eq 1 ]; then
    python3 train.py --npz "$NPZ" --out "$OUT" --init-full "$BESTF" $EXTRA \
      --batch 32 --threads 6 --lr "$LR" --steps "$CHUNK" --log-every 0 > "$OUT/chunk_$k.out" 2>&1
  else
    python3 train.py --npz "$NPZ" --out "$OUT" --resume $EXTRA \
      --batch 32 --threads 6 --lr "$LR" --steps "$CHUNK" --log-every 0 > "$OUT/chunk_$k.out" 2>&1
  fi
  W=$OUT/epoch_1_partial.weights.h5
  [ -f "$W" ] || { say "第 $k 块没出权重，停"; break; }
  cp "$W" "$OUT/chunk_$k.weights.h5"
  R=$(ev "$W"); H=$(evh "$W")
  S=$(echo "$R" | grep -o '全对 *[0-9]*' | grep -o '[0-9]*' | head -1)
  say "块 $k  $(grep -o 'loss [0-9.]*' "$OUT/chunk_$k.out" | tail -1)  $R  $H  当前最好 ${BEST}/35"
  if [ "${S:-0}" -gt "$BEST" ] 2>/dev/null; then
    BEST=$S; BESTF=$OUT/chunk_$k.weights.h5; cp "$BESTF" "$OUT/best.weights.h5"; NOC=0
  else
    NOC=$((NOC+1))
  fi
  [ $NOC -ge 2 ] && { say "连续 2 块没涨，停；最好在 $OUT/best.weights.h5"; break; }
  k=$((k+1))
done
say "收工：最好 ${BEST}/35"
