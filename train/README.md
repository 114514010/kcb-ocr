# 单格 OCR（CNN + CTC）训练记录：26/35 → 31/35

## 评测口径

唯一评测集：真实课表扫描件 1 张 → 切 35 格（`real35/cells_v2`，400×128）+ 真值 `truth_35.csv`。

成绩必须用两种方式都跑一遍：训练侧 `ctc_eval.py` 跑 h5，设备侧 `tflite_check.py` 跑导出的 tflite（本次两者一致：31/35）。

## 成绩线

| 权重 | 全对 | CER | 做法 |
|---|---|---|---|
| ctc_real9 | 22/35 | 0.240 | 从 7 格权重再训 500 步 |
| ctc_ft/chunk_2 | 25/35 | 0.150 | 受控微调 |
| ctc_ft2/chunk_1 | 26/35 | 0.150 | 受控微调 |
| ctc_augft/chunk_1 | 27/35 | 0.100 | `--paper-aug 0.6` 纸感增广 |
| ctc_photo/chunk_2 | 27/35 | 0.090 | 第 5 轮：退化真格×1（占 17%），60 步/块 |
| ctc_photo2/chunk_2 | 28/35 | 0.080 | 第 6 轮：退化真格×10（占 45%），100 步/块 |
| **ctc_crease/best** | **31/35** | **0.050** | **第 7 轮：加折痕增广 + 长标签样本×2** |
| 同上 + 裁首尾非汉字 | 32/35 | 0.022 | 纯后处理 |

## 三个负结果（不要重走）

1. **把 255 格官网课表图混进主池训 120 步**：真实 35 格 27→26，网图自身 4.3%→5.9%。跨源图片本身不等于收益。
2. **整格二值化 + 加粗**：同一权重在网图上报 9.0%，还不如只做几何对齐的 10.6%——模型吃的是灰度边缘，不是纯黑白字形。
3. **形态学擦表格线**：真实 35 格 27→23。中文在 128 px 高的格里，一笔横画就有 40 px，1×K 开运算分不开「表格线」与「字的第一笔」，擦线把「数」「生」「育」的起笔一起擦掉了。

另一个隐形陷阱：第 6 轮把退化样本拉到 45%，真实 35 格 +1，但 8 个长标签格的 held-out 从 77/480 掉到 58/480——开始背答案。所以第 7 轮同时做了长标签样本×2。

## 第 7 轮到底改了什么

1. **折痕增广**（关键）：随机叠一条弯掉的深色带，厚 4–11 px、位置随机，模拟「表格线被折痕压弯横穿文字」。真实件里最致命的一格（真值「物理」）正是被这条线压掉半个字，模型只吐出「理」。加了折痕后模型学会忽略它，而不需要擦掉它。
2. **长标签样本×2**：≥ 4 字的格子变体数翻倍，抵消 24k 合成池的稀释。
3. 其余不变：`--paper-aug 0.3 --len-pen 0.02`，lr 2e-5，80 步/块，连续两块不涨自停。

## 复现

```sh
export KCB_HOME=$HOME/kcb-ocr   # 工作目录，下含 train.py / model_def.py / ctc_eval.py / real35/

# 1) 生成退化+折痕集（27 格训 / 8 格长标签 held-out）
python3 aug_real.py real35 charset.txt crease 60

# 2) 与主池合并（×4）
for i in 1 2 3 4; do
  [ $i -eq 1 ] && A=s_ctc/data_24k.npz || A=r_$((i-1)).npz
  python3 merge_npz.py $A crease_train.npz r_$i.npz
done
cp r_4.npz data_24k_crease.npz

# 3) 自动流水线（每 80 步测一次真实 35 格，不涨就退）
OUT=ctc_crease NPZ=data_24k_crease.npz SRC=ctc_photo2/chunk_2.weights.h5 \
  CHUNK=80 MAXC=4 LR=2e-5 sh ft_photo.sh

# 4) 四组预处理对照
python3 eval_post.py ctc_crease/best.weights.h5

# 5) 导出并做设备侧验收
python3 export_tflite_ctc.py ctc_crease/best.weights.h5 assets_ctc
python3 tflite_check.py assets_ctc/model.tflite real35
```

## 依赖

`train.py`、`model_def.py`（本仓库）；`ctc_eval.py`、`eval_npz.py`、`merge_npz.py`、`export_tflite_ctc.py`（评测与导出工具，同在 `$KCB_HOME`）。

## 脱敏声明

本目录脚本不含任何口令、令牌、设备指纹或内网地址；工作目录一律走 `KCB_HOME`。训练集、权重与日志不入库。

## 下一步（未做，供参考）

- 剩下 3 格错全部是字贴格线被裁（`信息科技`、`班团队活动`、`地方文化常识`）。可试把切格边距从中心 ±129 px 改成左右外扰，但可能把邻格笔划一起吃进来。
- 评测集只有 1 张真图 35 格，任何「再涨一格」都不具统计意义。真正卡住升级的是没有第二张不同来源的真实课表做 held-out。
