"""Regression tests for the conservative batch math fixer."""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "fix_docs_math.py"


def test_repairs_known_safe_patterns_and_preserves_protected_regions():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import fix_docs_math

        source = (
            "中文相邻的公式$x_t$和 $x + y = z$。\n"
            "金额 $5 and $7 remain plain text.\n"
            "| 项目 | 公式 |\n"
            "| --- | --- |\n"
            r"| 范数 | $`\|x\|_2`$ |" + "\n"
            r"行内算子 $`\operatorname{Cov}(X,Y)`$。" + "\n"
            r"代码 `$x_t$` 与转义 \$x\$ 保持不变。" + "\n"
            "<!-- $z_t$ -->\n"
            '<span title="$q_t$">属性文字</span>\n'
            "```python\nliteral = '$x_t$'\n```\n"
            "```math\n"
            "p(x_{<i})\n"
            r"a &= b\\" + "\n"
            r"c &= d" + "\n"
            r"\operatorname{mean}_{i}(x_i)" + "\n"
            "```\n"
        )
        repaired = fix_docs_math.repair_text(source)
    finally:
        sys.path.remove(str(ROOT / "scripts"))

    assert "中文相邻的公式$`x_t`$和 $`x + y = z`$。" in repaired
    assert "金额 $5 and $7 remain plain text." in repaired
    assert r"| 范数 | $`\Vert x\Vert_2`$ |" in repaired
    assert r"$`\mathop{\mathrm{Cov}}\nolimits(X,Y)`$" in repaired
    assert r"代码 `$x_t$` 与转义 \$x\$ 保持不变。" in repaired
    assert "<!-- $z_t$ -->" in repaired
    assert '<span title="$q_t$">属性文字</span>' in repaired
    assert "literal = '$x_t$'" in repaired
    assert r"p(x_{\lt i})" in repaired
    assert r"a &= b\\ c &= d" in repaired
    assert r"\mathop{\mathrm{mean}}\nolimits_{i}(x_i)" in repaired


def test_dry_run_does_not_write_and_write_mode_applies_patch(tmp_path):
    page = tmp_path / "lesson.md"
    original = "中文公式$x_t$。\n"
    page.write_text(original, encoding="utf-8")
    env = os.environ.copy()

    dry_run = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path)],
        capture_output=True, text=True, timeout=10, env=env,
    )
    assert dry_run.returncode == 0
    assert "-中文公式$x_t$。" in dry_run.stdout
    assert "+中文公式$`x_t`$。" in dry_run.stdout
    assert page.read_text(encoding="utf-8") == original

    apply = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--write"],
        capture_output=True, text=True, timeout=10, env=env,
    )
    assert apply.returncode == 0
    assert page.read_text(encoding="utf-8") == "中文公式$`x_t`$。\n"


def test_context_dependent_details_block_is_left_for_manual_review(tmp_path):
    page = tmp_path / "lesson.md"
    original = "<details>\n```math\nx=1\n```\n</details>\n"
    page.write_text(original, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path), "--write"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0
    assert page.read_text(encoding="utf-8") == original
    assert "Manual review or unsupported format issues remain" in result.stderr
    assert "math inside details" in result.stderr
