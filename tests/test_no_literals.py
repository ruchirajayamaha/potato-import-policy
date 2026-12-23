"""Guard against reintroducing the earlier report's fixed elasticity estimates."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_ESTIMATES = {0.87, 1.52, -0.85, -2.48, -0.98, 0.303, -0.067, 0.502, -0.342, 0.277}


def test_no_elasticity_literals():
    violations = []
    for directory in (ROOT / "scripts", ROOT / "app"):
        for path in directory.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            # Python stores the sign separately, e.g. -2.48 is USub(Constant(2.48)).
            signed = {
                node.operand: -node.operand.value
                for node in ast.walk(tree)
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, float)
            }
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    value = signed.get(node, node.value)
                    if value in PAPER_ESTIMATES:
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno} uses {value}")

    assert not violations, "\n".join(violations)
