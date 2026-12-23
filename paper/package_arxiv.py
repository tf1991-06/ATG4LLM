"""Build the paper's source ZIP with only the TeX inputs and vector figures."""
from pathlib import Path
import argparse
import re
import zipfile

ROOT = Path(__file__).resolve().parent
INCLUDE = re.compile(r"\\(input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}")


def inputs():
    # The manuscript uses flat, literal filenames and a manual bibliography.
    files = {}
    todo = ["main.tex"]
    while todo:
        name = todo.pop()
        if name in files:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.(tex|pdf)", name):
            raise ValueError(f"Unexpected input name {name}")
        data = (ROOT / name).read_bytes()
        files[name] = data
        if name.endswith(".tex"):
            for command, target in INCLUDE.findall(data.decode("utf-8")):
                if "." not in target:
                    target += ".tex" if command == "input" else ".pdf"
                todo.append(target)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("ATG4LLM_v1.4_arXiv.zip"))
    path = parser.parse_args().archive
    if path.suffix.lower() != ".zip":
        parser.error("provide a ZIP filename")
    files = inputs()
    with zipfile.ZipFile(path, "x") as archive:
        for name in sorted(files, key=lambda n: (n != "main.tex", n)):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, files[name], compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(files):
            raise ValueError("archive verification failed")
    print(f"{path} contains {len(files)} files. Compile main.tex with pdfLaTeX.")


if __name__ == "__main__":
    main()
