"""Copy docs/ to the arid-gw/arid-gw.github.io repository, served at https://arid-gw.github.io/ .

Run after pushing a change under docs/ (and after tools/stamp_version.py). The site repository holds
only the built page; this repository stays the source. Needs git push access to arid-gw.
"""
import pathlib, shutil, subprocess, sys, tempfile

SITE = "https://github.com/arid-gw/arid-gw.github.io.git"
ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"


def git(*a, cwd):
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    src = git("rev-parse", "--short", "HEAD", cwd=ROOT)
    dirty = git("status", "--porcelain", "docs", cwd=ROOT)
    if dirty:
        sys.exit("docs/ has uncommitted changes; commit them first so the site matches a source commit.")
    with tempfile.TemporaryDirectory() as tmp:
        site = pathlib.Path(tmp) / "site"
        subprocess.run(["git", "clone", "-q", "--depth", "1", SITE, str(site)], check=True)
        for p in site.iterdir():
            if p.name != ".git":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        shutil.copytree(DOCS, site, dirs_exist_ok=True)
        (site / "README.md").write_text(
            "Built page of the optimal groundwater depth calculator, served at https://arid-gw.github.io/ .\n\n"
            "Source: https://github.com/yunluhaha/optimal-groundwater (folder docs/). Do not edit here; "
            "changes are copied over by tools/publish_site.py.\n", encoding="utf-8")
        git("add", "-A", cwd=site)
        if not git("status", "--porcelain", cwd=site):
            print("site already up to date"); return
        git("-c", "core.autocrlf=false", "commit", "-q", "-m", f"Publish docs/ from source {src}", cwd=site)
        git("branch", "-M", "main", cwd=site)
        git("push", "-q", "origin", "main", cwd=site)
        print(f"published source {src} to arid-gw.github.io")


if __name__ == "__main__":
    main()
