"""Package Overleaf-ready Springer Nature Virtual Reality manuscript files into a clean ZIP archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import zipfile


DEFAULT_LATEX_DIR = Path(__file__).resolve().parents[1] / "paper" / "latex"
DEFAULT_OUTPUT_ZIP = Path(__file__).resolve().parents[1] / "dist" / "webar_bbo_overleaf.zip"


def collect_latex_sources(latex_dir: Path) -> list[Path]:
    """Validate the manuscript and collect its TeX and image inputs."""
    main_tex = latex_dir / "main.tex"
    bib_file = latex_dir / "references.bib"
    if not main_tex.is_file():
        raise FileNotFoundError(f"Missing manuscript file: {main_tex}")
    if not bib_file.is_file():
        raise FileNotFoundError(f"Missing BibTeX file: {bib_file}")

    files: list[Path] = [main_tex, bib_file]
    main_text = main_tex.read_text(encoding="utf-8")
    if "`" in main_text:
        raise ValueError(f"Raw Markdown backtick found in {main_tex}")

    input_targets = re.findall(r"\\input\{([^}]+)\}", main_text)
    for target in input_targets:
        rel = target if target.endswith(".tex") else f"{target}.tex"
        target_path = latex_dir / rel
        if not target_path.is_file():
            raise FileNotFoundError(f"Missing \\input target: {target_path}")
        fig_text = target_path.read_text(encoding="utf-8")
        if "`" in fig_text:
            raise ValueError(f"Raw Markdown backtick found in {target_path}")
        if target_path not in files:
            files.append(target_path)

    for source in list(files):
        if source.suffix != ".tex":
            continue
        source_text = source.read_text(encoding="utf-8")
        for rel in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", source_text):
            target = latex_dir / rel
            if not target.is_file():
                raise FileNotFoundError(f"Missing image in {source.name}: {target}")
            if target not in files:
                files.append(target)

    for name in ("README_SPRINGER_V3.md", "SPRINGER_TEMPLATE.sha256"):
        source = latex_dir / name
        if source.is_file():
            files.append(source)

    return files


def pack_overleaf(latex_dir: Path = DEFAULT_LATEX_DIR, output_zip: Path = DEFAULT_OUTPUT_ZIP) -> list[tuple[str, int]]:
    """Build the Overleaf archive with all manuscript source and figure inputs."""
    files = collect_latex_sources(latex_dir)
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    manifest: list[tuple[str, int]] = []
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = file_path.relative_to(latex_dir).as_posix()
            zf.write(file_path, arcname=arcname)
            manifest.append((arcname, file_path.stat().st_size))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package Overleaf-ready Springer Nature Virtual Reality LaTeX bundle."
    )
    parser.add_argument(
        "--latex-dir",
        type=Path,
        default=DEFAULT_LATEX_DIR,
        help="Path to paper/latex directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Destination ZIP path",
    )
    args = parser.parse_args()

    manifest = pack_overleaf(args.latex_dir, args.output)
    print(f"Created Overleaf bundle: {args.output}")
    for arcname, size in manifest:
        print(f"  - {arcname} ({size} bytes)")


if __name__ == "__main__":
    main()
