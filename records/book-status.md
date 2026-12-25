# 教科书进度（2026-12-25）

蓝图见 [curriculum.md](../docs/curriculum.md)，标准见 [content-guide.md](../docs/content-guide.md)，符号见 [notation.md](../docs/notation.md)「全书统一约定」。写作与审稿的共享说明见 [book-agent-brief.md](book-agent-brief.md)。

## 各章状态

| 章 | 状态 |
| --- | --- |
| 01–14 | 初稿、独立审稿、可读性修订完成 |
| 15、17–26 | 初稿、独立审稿（含可读性修订）完成 |
| 16 | 初稿、独立审稿完成 |
| 00、27 | 初稿完成，主编通读一遍；没有另派独立审稿 |

本轮的变化：补完 00、15–17、19–27 的正文；新增第八部分三个专题章（24 信号视角、25 高效高分辨率生成、26 世界模型与生成系统），原 24 章“进入研究”改为 27；每章加入“先用大白话说一遍”和手算小例子；旧理论章 00–05 移入 `docs/chapters/_archive/`；术语表按全书锚点重建；新增 PDF 构建工具 `scripts/pdf/`。

## PDF

```bash
cd scripts/pdf && npm ci && cd ../.. && node scripts/pdf/build.mjs
```

输出 `artifacts/pdf/genai-study-book.pdf`（不入库）；仓库根目录的 `genai-study-book.pdf` 是用 `--out` 编出的快照，已入库，不要每次小改都更新它。`--only 05,07` 只编指定章。需要 Node、Chromium（Playwright）和 Noto CJK 字体；公式报错、图片缺失、内容溢出或链接失效时退出码为 1。

## 尚未完成

- **论文细节核对。** 10 章 §10 与 15–27 章已对照 arXiv 原文核对；少数条目只有官方代码或二手来源，清单在 [book-editor-notes.md](book-editor-notes.md) 末节。
- **Zotero 同步。** 各章新增论文没有写入 Zotero 的 `genai_study` collection（本环境没有 Zotero）。论文清单以各章“论文谱系与阅读指引”一节为准，`curriculum.md` 的分级表只列规划时的核心论文。
- **较慢的绘图脚本。** 在四核共享 CPU 上，`book15_students.py` 约 20 分钟、`book24_sasnet.py` 超过 10 分钟、`book26_toy_world.py` 约 2–8 分钟、`book23_pointset.py` 约 4 分钟。图已入库，读者无须重跑。审稿时没有重跑 `book15_students.py` 与 `book24_sasnet.py` 的三种子均值（后者只抽查了一个种子）。
- **玩具实验的适用范围。** 27 章的二维实验里 logit-normal 抽样比均匀抽样差，25 章的玩具缓存略逊于直接减步数，正文已照实写出并解释原因；不能外推到大模型。

## 检查记录（2026-12-25，Linux 四核 CPU，PyTorch 2.6.0，Python 见 quality 日志）

- `bash scripts/quality.sh`：退出码 0，含文档检查（2372 条本地链接）、19 个教学例子、226 项测试和各冒烟运行。锁文件里的 `+cpu` 轮子在本环境下载不到，PyTorch 改从 PyPI 安装同版本。
- `node scripts/pdf/build.mjs`：退出码 0，685 页，40.3 MiB；抽看约 70 页。`shrink.mjs` 做无损压缩（图片改用 PNG 预测或调色板编码，合并相同的流），压缩前为 63.4 MiB。压缩前后对比：175 张图解码后逐字节相同；全书 40 dpi 渲染只有第 446 页不同，该页在 110 dpi 和 poppler 下一致。PyMuPDF 的 `garbage=4` 会损坏 7 页的字形，不要用。
