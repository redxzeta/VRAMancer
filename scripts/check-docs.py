"""Check local Markdown links, the source map and named Go regression tests."""
from pathlib import Path
import re
import sys

root = Path.cwd()
pages = [Path(name) for name in ("README.md", "AGENTS.md", "CLAUDE.md", "ROADMAP.md")]
pages.extend(sorted(Path("docs").glob("*.md")))
tests = set()
for package in ("cmd", "internal"):
    for source in Path(package).rglob("*_test.go"):
        tests.update(re.findall(r"^func (Test\w+)\(", source.read_text(), re.M))

errors = []
for page in pages:
    for number, line in enumerate(page.read_text().splitlines(), 1):
        references = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", line)
        for ref in references:
            if ref.startswith(("http://", "https://", "mailto:")):
                continue
            target = (page.parent / ref).resolve()
            if not target.is_relative_to(root) or not target.exists():
                errors.append(f"{page}:{number} missing local link {ref}")
        if page.name == "AGENTS.md":
            for ref in re.findall(r"`((?:cmd|internal)/[^`]+)`", line):
                if not Path(ref).is_file():
                    errors.append(f"{page}:{number} missing source {ref}")
        for name in re.findall(r"`(Test\w+)`", line):
            if name not in tests:
                errors.append(f"{page}:{number} unknown regression {name}")

if errors:
    sys.exit("\n".join(errors))
print(f"Checked local links, source map and test references in {len(pages)} guides.")
