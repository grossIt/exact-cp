"""The README names the version twice in its badge; it must be the version of the package."""
import re
from pathlib import Path

import exact_cp


def test_readme_badge():
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert re.findall(r"badge/version-([^-]+)-|alt=\"Version ([^\"]+)\"", readme) == [
        (exact_cp.__version__, ""), ("", exact_cp.__version__)]
