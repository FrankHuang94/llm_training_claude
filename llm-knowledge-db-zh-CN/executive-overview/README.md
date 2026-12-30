# 执行概览（Executive Overview）· 源文件

本目录是 [`../LLM训练知识库_执行概览.pdf`](../LLM训练知识库_执行概览.pdf) 的 Markdown 源文件：约 65 页、16 章、13 幅图解，把完整知识库（73 个主题文件）浓缩为一份可在一到两天内读完的中文概览，用于快速建立全局认知与准备面试。

- `ch00_guide.md` … `ch15_reading_plan.md`：按章节顺序排列，每个文件一章（一个 `#` 标题），`##` 小节会出现在 PDF 目录中。
- 每章以"本章要点"开头，每节以"深入阅读"结尾，指向完整知识库中的对应文件。
- 内容截至 2026 年 12 月，仅提炼自本知识库；如有歧义，以英文原版 `llm-knowledge-db/` 为准。

重新生成 PDF（在仓库根目录运行）：

```bash
python3 llm-knowledge-db-zh-CN/_build/build_overview.py
```

## 图解（`figures/`）

13 幅图按 visual-explainer 方法绘制：每幅图都由脚本里的小模型算出（如 KV 缓存字节数、Chinchilla 等算力曲线、流水线调度、FP4 量化误差、投机解码期望产出），图上的数字就是计算结果。每幅图配一段 `fX_Y_*.md`（标题、要点、元素表、依据与来源），已插入对应章节。绘图依赖 Python 3、shapely、numpy、scipy 与 Playwright（Chromium），共用样式在 `figures/kit/zh.py`。

重新生成某幅图并检查标注：

```bash
cd llm-knowledge-db-zh-CN/executive-overview/figures && python3 f4_2_pipeline_bubble.py && python3 kit/look.py f4_2_pipeline_bubble.svg /tmp/f42.png
```

