import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("plugins", ["", "backup", "sync", "management,backup,sync"])
def test_document_only_process(tmp_path, plugins):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parents[1] / "src"), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(Path(__file__).with_name("plugin_scenario.py")), plugins],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        encoding="utf8",
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
