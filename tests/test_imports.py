"""Guard the import convention: modules in src/ and eval/ are imported by their bare name.
'from src import X' / 'from eval.X import' only work when the current folder is on sys.path
(python -m ...), and break in CI (plain `pytest`) -> regression of the first CI run."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(r"^\s*(from\s+(src|eval)(\.|\s+import)|import\s+(src|eval)\b)", re.M)


def test_no_package_style_imports():
    offenders = [f"{p.relative_to(ROOT)}: {m.group(0).strip()}"
                 for folder in ("src", "eval", "tests")
                 for p in (ROOT / folder).rglob("*.py")
                 for m in FORBIDDEN.finditer(p.read_text(encoding="utf-8"))]
    assert not offenders, "use bare imports (import config, from rag import ...):\n" + "\n".join(offenders)
