"""Repository convention: code is documented with docstrings, never with comments.

Only tool directives (`# noqa`, `# ty: ignore`, `# type:`, `# fmt:`, `# pragma`) may appear as
comments in Python files under `src/`, `tests/` and `examples/`.
"""

import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).parents[1]
DIRECTIVE = re.compile(r"#\s*(noqa|ty:|type:|fmt:|pragma)")


def test_python_files_have_no_comments_besides_tool_directives():
    found = [
        f"{path.relative_to(ROOT)}:{tok.start[0]}: {tok.string}"
        for folder in ("src", "tests", "examples")
        for path in sorted((ROOT / folder).rglob("*.py"))
        for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline)
        if tok.type == tokenize.COMMENT and not DIRECTIVE.match(tok.string)
    ]
    assert not found, "Move these into docstrings:\n" + "\n".join(found)
