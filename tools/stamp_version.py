"""Stamp docs/index.html asset links with ?v=<hash of docs/js + docs/css> so a release loads as one set.

GitHub Pages serves files with a 10-minute browser cache; without the stamp a returning visitor can get an
old model.js together with a new app.js for a few minutes after a push. Run after any change under docs/.
"""
import hashlib, pathlib, re

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
h = hashlib.sha1()
for p in sorted(list((DOCS / "js").glob("*.js")) + list((DOCS / "css").glob("*.css"))):
    h.update(p.name.encode()); h.update(p.read_bytes())
v = h.hexdigest()[:8]
idx = DOCS / "index.html"
s = idx.read_text(encoding="utf-8")
s2 = re.sub(r'((?:href|src)="(?:css|js)/[\w.]+\.(?:css|js))(?:\?v=\w+)?"', r'\1?v=' + v + '"', s)
idx.write_text(s2, encoding="utf-8", newline="")
print("asset version", v, "(changed)" if s2 != s else "(unchanged)")
