"""Check the wiki against a fetched release commit before publishing."""

from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess
import sys


class Wiki(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key == "id":
                if value in self.ids:
                    raise ValueError(f"Duplicate ID: {value}")
                self.ids.add(value)
            if key in {"href", "src"}:
                self.links.add(value)


def audit(revision):
    sha = subprocess.check_output(["git", "rev-parse", "--verify", revision + "^{commit}"], text=True).strip()
    root = Path(__file__).resolve().parents[1]
    html = (root / "index.html").read_text()
    wiki = Wiki()
    wiki.feed(html)
    wiki.close()
    for text in [html, (root / "week1/README.md").read_text()]:
        if sha not in text or sha[:7] not in re.findall(r"\b[0-9a-f]{7}\b", text):
            raise ValueError(f"Missing release pin {sha[:7]}")
        for ref in re.findall(r"\b[0-9a-f]{7,40}\b", text):
            if not ref.isdecimal() and not sha.startswith(ref):
                raise ValueError(f"Unexpected revision {ref}")
    repo = "https://github.com/ammarfatehi/boomerangFuu-Sim/"
    for url in sorted(wiki.links):
        if url.startswith("#"):
            if url[1:] not in wiki.ids:
                raise ValueError(f"Missing target {url}")
        elif url.startswith(repo):
            ref = url.removeprefix(repo)
            if ref in {"tree/release/v0.1.0", f"commit/{sha}"}:
                continue
            if ref.startswith("blob/docs/week-1/docs/"):
                path = ref.removeprefix("blob/docs/week-1/docs/")
                if not (root / path).is_file():
                    raise ValueError(f"Missing wiki file {path}")
                continue
            kind, commit, path = ref.split("/", 2)
            if kind not in {"tree", "blob"} or commit != sha:
                raise ValueError(f"Unpinned release link {url}")
            subprocess.run(["git", "cat-file", "-e", f"{sha}:{path}"], check=True)
        elif not url.startswith("https://") and not (root / url).is_file():
            raise ValueError(f"Missing asset {url}")
    print(f"Verified release {sha[:7]}, internal links, source paths and local assets.")


if __name__ == "__main__":
    audit(sys.argv[1] if len(sys.argv) > 1 else "origin/release/v0.1.0")
