from pathlib import Path
import shutil
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_fullscreen_opening_can_be_skipped_to_workspace(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    assets = tmp_path / "assets"
    assets.mkdir()
    Image.new("RGB", (8, 8), color="#123a50").save(assets / "coastaction_intro_poster.png")
    app = AppTest.from_string(
        f"from pathlib import Path\nfrom coastaction.ui.workspace import render\nrender(Path({str(tmp_path)!r}))",
        default_timeout=30,
    ).run()
    assert not app.exception and app.button(key="open_coastaction")
    app.button(key="open_coastaction").click().run()
    assert not app.exception and any("first data case" in x.value for x in app.info)
    assert not any(b.key == "open_coastaction" for b in app.button)
