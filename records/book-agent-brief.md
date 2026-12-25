# Shared brief for genai_study book agents

Repo: /Users/hfengac/workspace/genai_study, branch `main` (already checked out). Do NOT switch branches, commit, or push — the editor commits. Other agents are editing other chapter files in the same checkout at the same time: touch only the files you own (listed in your task).

## Read first (in this order)
1. `docs/content-guide.md` — the primary standard. Every rule there applies. Chapter template, 11 principles, anti-patterns, review checklist.
2. `docs/notation.md`, especially the section「全书（docs/book）统一约定」— book-wide notation. Three time conventions (discrete t, diffusion time u with u=0 data, flow time t with t=0 noise), x_0 = data only, ℓ = log-SNR, λ = loss weight, η = sampling stochasticity, δ = Langevin step, g: z→x / f = g^{-1}, Str = straightness, τ local only.
3. `docs/curriculum.md` — the book blueprint: your chapter's core question, the results that must be derived, tiered papers, source material.
4. `CONTRIBUTING.md` — math formatting rules (enforced by `scripts/check_docs.py`):
   - inline `$`TeX`$`, display in ```math fences
   - no raw `<` inside math: write `\lt ` (with trailing space)
   - never end a physical line with `\\`; keep the next item on the same line
   - no `\operatorname`; use `\mathop{\mathrm{..}}\nolimits`
   - in tables use `\Vert` for norms and `\lvert \rvert` for absolute values
   - no math fences inside `<details>`
5. A finished example of the target style: `docs/book/05-ddpm.md` and `docs/book/07-flow-matching.md` (wave-1 drafts).

## Reader
Haoan: CS PhD in neural fields / INR / 3D vision, strong PyTorch, has seen generative models but wants to master them deeply — both the knowledge (derive from first principles, know why each design choice exists) and the paper background (know the lineage, place a new paper in it). He reads on GitHub. Chinese prose, English terms on first use.

## Style
- Teach, don't audit. Conclusion and derivation first, conditions compressed to one sentence after.
- No defensive phrasing (no 需要注意 / 不能简单地说 / 诚实地说 / disclaimers). Real traps: one sentence, once.
- Every core result: figure + full derivation (each step names the fact used) + minimal code (≤ ~15 lines, symbols mapped to formula).
- Paper lineage section with 必读/应读/了解 tiers; 必读 papers get section- and equation-level reading guides. Every section/equation number you cite must be checked against the paper (arXiv abs/HTML, ar5iv). If you could not verify a number, cite by section name instead and list it in your report.
- Frontier results carry a year.

## Tooling
- Python: `.venv/bin/python` (numpy, torch, matplotlib; no SciPy — don't add it).
- Figures: scripts go in `scripts/figures/bookNN_*.py`, images in `docs/assets/bookNN-*.png`, dpi 160, layout="constrained", legends must not cover data (use `fig.legend(..., loc="outside lower center")` when crowded). Axis labels in English if CJK fonts are missing; captions in Chinese in the markdown. Look at every figure you produce (Read the PNG) before finishing.
- Checks before you finish: `.venv/bin/python scripts/check_docs.py` (0 errors) and `.venv/bin/python -m pytest -q tests/test_docs.py`.
- Cross-links to chapters not yet written are fine (placeholders exist for every chapter file in `docs/book/`).

## Report (your final message)
Keep it under ~400 words:
- what you wrote/changed (files, line count, figures)
- new symbols you introduced that should go into notation.md; glossary terms worth adding
- papers you added beyond the curriculum list (with arXiv IDs you verified)
- citation numbers you could not verify; claims you are unsure about
- anything that conflicts with another chapter

# Addendum 2026-12-25 (overrides the lines above where they differ)

- Checkout: `/home/user/genai_study`. Do not run any git write command; the editor commits.
- The chapter list changed: 24 信号视角, 25 高效高分辨率生成, 26 世界模型与生成系统, 27 进入研究 (was 24).
- **Readability is the top request.** The reader finds parts of the book hard to follow. Therefore, in every chapter:
  - Open the body with a short plain-language section 「先用大白话说一遍」 (150–300 字, right after the 带走 table): the problem, the one idea, the one picture/analogy. No undefined symbols.
  - Before each long derivation: one sentence saying what we want and why; after it: one sentence of intuition. Say in words what each new symbol is when it appears, and re-state (not just point to) any result borrowed from another chapter.
  - Give at least one small numeric example worked by hand for each core result. Short sentences; one idea per paragraph.
  - Prefer fewer, deeper results over coverage. Target 35–55 KB per new chapter.
- arXiv is NOT reachable from here (do not retry it or change any network setting). Use WebSearch to verify titles, IDs, claims and numbers. Cite sections by name unless you verified the number; never invent an equation/section number or a benchmark figure. List every unverified item in your report as `章 | claim | paper`.
- Python: set `OMP_NUM_THREADS=1`; keep each script under ~3 minutes; many agents share 4 cores. Wait for `.venv/bin/python -c "import torch"` to work if it is still installing.
- The book is also compiled to PDF by a Markdown→HTML→PDF tool with KaTeX: use only standard LaTeX math that KaTeX supports; images via `![alt](../assets/..)`; `<details>` is printed expanded.
- Temporary files: only under `/tmp/claude-0/s/592084745642/scratchpad/<your-chapter>/`.
- Do not run the whole test suite; run `scripts/check_docs.py` and fix errors in your own files only.
- Final report ≤ 250 words.
