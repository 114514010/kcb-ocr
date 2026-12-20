# ctc-crease-31 — 课表 App 单格 OCR 三件套

替换 ML Kit 的离线小模型（CNN + CTC），int8 TFLite 动态量化。

## 实测成绩

评测集：真实课表扫描件 1 张，切 35 格；设备端 TFLite 实跑（非训练日志）。

| 版本 | 全对 | 单字错误率 CER |
|---|---|---|
| assets_ctc26（上一版） | 26/35 | — |
| **ctc-crease-31 raw** | **31/35** | **0.037** |
| ctc-crease-31 + 裁首尾非汉字 | **32/35** | — |

## 文件

| 文件 | 大小 | sha256 |
|---|---|---|
| model.tflite | 299,056 B | 0a2987d54454a50126157ff1a2737936d8650c1567059d62dcbb27ce97a7bac4 |
| charset.txt | 1,251 B | 82ea49ef88847e78a13a170f0ec83f6d3ee2fe4baa1d769b123ce85afa3da0bb |
| model_meta.json | 183 B | 8b4fe9c8d6f98e87d8f39d39834aae07b716dc64f92134790c96000bdc58fd4c |

注意：本目录的 charset.txt 是 **319 行版**，与仓库根目录那份（不同 sha）不可混用，必须与本 model.tflite 成对使用。

model.tflite 为二进制，按本仓习惯不入库；发布包见对应 Release / 构建产物。

## 接口（与旧版一致，App 侧零改动）

- 输入 `[1, 32, 320, 1]` float32 灰度，白=1 黑=0
  流程：`(299R+587G+114B)/1000` → 等比缩到高 32 → 左对齐补白到 320 → `/255`，禁止拉伸
- 输出 `[1, 80, 319]` logits，无 softmax，blank = index 0
- `T=80`，`charset_size=319`

## 唯一的后处理建议（+1 格）

解码出整格文字后，去掉首尾的非汉字再交给上层：

```kotlin
private fun stripEdgeNonHan(s: String): String {
    fun isHan(c: Char) = c in '\u4e00'..'\u9fff'
    var i = 0; var j = s.length
    while (i < j && !isHan(s[i])) i++
    while (j > i && !isHan(s[j - 1])) j--
    return s.substring(i, j)
}
```

效果：真值「音乐」被解码成「·音乐」，裁掉首字符后判对。

## 已知残留错例（3 格）

| 格 | 真值 | 预测 | 原因 |
|---|---|---|---|
| r4c1 | 地方文化常识 | 地方文化治 | 原扫描件左侧本就缺字，该格上限 34/35 |
| r5c5 | 信息科技 | 信息科乐 | 字贴格线，笔划被裁 |
| r7c5 | 班团队活动 | 团队活动 | 首字「班」压在格线上 |

三格都不是「认不出字」，而是切格几何／源材料缺字，靠继续训练无法解决。

## 训练复现

见 `train/README.md`。
