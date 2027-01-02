"""Make a portable Windows source kit and a data-only archive, without git or a venv on the target."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data/training")


def inputs():
    report = DATA / "win-b2-split-cost-20270101/single-main/metrics.json"
    meta = json.loads((ROOT / report).read_text(encoding="utf8"))
    actors = Path(meta["parent"].replace("\\", "/"))
    files = [report, actors / "actor-901.pt", actors / "actor-907.pt", Path(meta["history"].replace("\\", "/"))]
    for path in files:
        if not (ROOT / path).resolve().is_relative_to((ROOT / DATA).resolve()):
            raise ValueError(f"Expected project-local input: {path}")
    return files


def bundle(name, files, manifest="B24-SHA256.txt"):
    dest = ROOT / DATA / name
    with ZipFile(dest.with_suffix(".tmp"), "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(ROOT / path, path.as_posix())
        archive.writestr(manifest, "".join(
            f"{sha256((ROOT / path).read_bytes()).hexdigest()}  {path.as_posix()}\n" for path in files))
    with ZipFile(dest.with_suffix(".tmp")) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid archive")
    dest.with_suffix(".tmp").replace(dest)
    print(dest, dest.stat().st_size, "bytes")


def portable_code():
    code = [Path("scripts") / name for name in ("run_b24_large.cmd", "setup_b24.cmd")]
    code += [Path("docs/b24-long-run.md"), Path("pyproject.toml")]
    for package in ("src/guai_zero", "benchmarks"):
        code.extend(sorted(p.relative_to(ROOT) for p in (ROOT / package).rglob("*.py")
                           if not p.name.startswith("._")))
    return code


if __name__ == "__main__":
    data = inputs()
    bundle("b24-inputs.zip", data)
    bundle("b24-portable.zip", data + portable_code())
