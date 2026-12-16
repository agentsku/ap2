"""The shipped example must keep working end to end."""

import runpy
from pathlib import Path

EXAMPLE = Path(__file__).parents[1] / "examples" / "ap2_checkout" / "main.py"


async def test_example_runs(capsys):
    await runpy.run_path(str(EXAMPLE))["main"]()
    assert "Completed checkout" in capsys.readouterr().out
