"""The dashboard's JavaScript formula must match the Python model, and the page must be safe.

Needs web/index.html (run `python export_web.py` first). The parity test needs Node.js.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "web" / "index.html"
SITE = ROOT / "site" / "index.html"
pytestmark = pytest.mark.skipif(not PAGE.exists(), reason="run export_web.py first")

PAIRS = [("Kansas City Chiefs", "Buffalo Bills", False), ("Detroit Lions", "Miami Dolphins", True),
         ("Philadelphia Eagles", "Dallas Cowboys", False)]

NODE = r"""
const fs=require('fs');const s=fs.readFileSync(process.argv[2],'utf8');
const i=s.indexOf('const D=');const D=eval('('+s.slice(i+8,s.indexOf(';</script>',i))+')');
const code=s.slice(s.indexOf('const Phi='),s.indexOf('function fillSelects'));
const L=D.nfl;const T=Object.fromEntries(L.teams.map(t=>[t.name,t]));
const f=new Function('LL',code+';L=LL;return {predict};')(L);
const pairs=JSON.parse(process.argv[3]);
console.log(JSON.stringify(pairs.map(([h,a,n])=>f.predict(T[h],T[a],n,new Set()).m)));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_javascript_matches_python(nfl_pred, tmp_path):
    script = tmp_path / "p.js"
    script.write_text(NODE.replace("let L,T;", ""))
    out = subprocess.run(["node", str(script), str(PAGE), json.dumps(PAIRS)],  # noqa: S603,S607
                         capture_output=True, text=True, check=True, timeout=60)
    js = json.loads(out.stdout)
    for (h, a, n), m in zip(PAIRS, js):
        assert abs(nfl_pred.predict(h, a, n)["home_margin"] - m) < 0.05, (h, a)


def test_embedded_data_cannot_break_out_of_script():
    s = PAGE.read_text()
    i = s.index("const D=")
    data = s[i:s.index(";</script>", i)]
    assert "<" not in data


def test_public_site_has_strict_csp():
    if not SITE.exists():
        pytest.skip("no site build")
    s = SITE.read_text()
    assert "Content-Security-Policy" in s and "default-src 'none'" in s
    assert "connect-src 'none'" in s and "'unsafe-inline'" not in s.split("script-src")[1].split(";")[0]


def test_hostile_names_render_as_text(tmp_path):
    """Inject HTML into a team and player name; it must show as text, never run."""
    pw = pytest.importorskip("playwright.sync_api")
    s = SITE.read_text() if SITE.exists() else PAGE.read_text()
    evil = '<img src=x id=pwned onerror=alert(1)>'
    i = s.index("const D=") + 8
    j = s.index(";</script>", i)
    d = json.loads(s[i:j].replace("\\u003c", "<"))
    d["nfl"]["teams"][0]["name"] = evil
    d["nfl"]["teams"][0]["players"][0]["n"] = evil
    payload = json.dumps(d).replace("<", "\\u003c")
    page = (s[:i] + payload + s[j:]).replace("Content-Security-Policy", "x-disabled-for-test")
    f = tmp_path / "evil.html"
    f.write_text(page)
    with pw.sync_playwright() as p:
        exe = shutil.which("google-chrome")
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = b.new_page()
        dialogs = []
        pg.on("dialog", lambda dlg: (dialogs.append(1), dlg.dismiss()))
        pg.goto(f.as_uri())
        pg.select_option("#home", label=evil)
        pg.wait_for_timeout(300)
        assert pg.locator("#pwned").count() == 0 and not dialogs
        b.close()
