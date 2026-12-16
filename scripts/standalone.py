"""Bundle the scorecard dashboard and a trusted snapshot into one offline HTML file."""

import argparse
import re
from pathlib import Path


DOCS = (Path(__file__).resolve().parents[1] / "docs").resolve()


def bundle(snapshot: Path) -> str:
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    assets = {
        '<link rel="stylesheet" href="dashboard.css">': DOCS / "dashboard.css",
        '<script src="snapshot.js"></script>': snapshot,
        '<script src="scoring.js"></script>': DOCS / "scoring.js",
        '<script src="dashboard.js"></script>': DOCS / "dashboard.js",
    }
    for marker, path in assets.items():
        if html.count(marker) != 1:
            raise ValueError(f"Expected one occurrence in index.html: {marker}")
        content = path.read_text(encoding="utf-8-sig")
        tag = "style" if marker.startswith("<link") else "script"
        # Do not let a literal closing tag inside a string end the inline block.
        content = re.sub(rf"</(?={tag})", r"<\\/", content, flags=re.IGNORECASE)
        html = html.replace(marker, f"<{tag}>\n{content}\n</{tag}>")
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot", type=Path, default=DOCS / "snapshot.js",
        help="Local snapshot.js to embed. Keep bundles with private rules private.",
    )
    parser.add_argument("--output", type=Path, required=True, help="HTML file outside docs/")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(DOCS) or output.suffix.lower() != ".html":
        parser.error("Choose an .html file outside the docs directory.")
    if output == args.snapshot.resolve():
        parser.error("The output must differ from the snapshot.")
    try:
        html = bundle(args.snapshot)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
