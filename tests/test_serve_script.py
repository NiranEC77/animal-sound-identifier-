from pathlib import Path
import subprocess


def test_serve_script_is_valid_bash():
    script = Path(__file__).resolve().parents[1] / "scripts" / "serve.sh"
    assert script.is_file()
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text()
    assert "m venv" in text
    assert "animal-id" in text
    assert "--serve" in text
    assert "externally-managed" not in text
    assert ".[ui]" in text
