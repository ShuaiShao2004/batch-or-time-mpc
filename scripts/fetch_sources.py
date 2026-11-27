"""Download the versioned OSQP fixture, the Go2 subset of mpx, and other pinned mpx robots."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import xml.etree.ElementTree as ET


MPX_REVISION = "76ac402434ea2e6b33ba63ea2b2b52be7188f653"
SOLVER_REVISION = "2b7cbac2bc34750903bc83722affff2237a12b15"
REGULARIZED_LQR_REVISION = "eaa9d511ac361b38c548df990e9624acc0371664"
OSQP_URL = "https://raw.githubusercontent.com/osqp/osqp/v1.0.0/docs/examples/mpc.rst"


def download(url: str) -> bytes:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
    raise AssertionError("Unreachable download state")


def fetch_solver(source_dir: Path) -> Path:
    target = source_dir / "jax_ocp_solvers"
    if target.is_dir():
        return target
    url = (
        "https://codeload.github.com/iit-DLSLab/jax_ocp_solvers/tar.gz/"
        f"{SOLVER_REVISION}"
    )
    with TemporaryDirectory(dir=source_dir) as temp:
        stage = Path(temp)
        archive = stage / "solvers.tar.gz"
        archive.write_bytes(download(url))
        with tarfile.open(archive) as tar:
            tar.extractall(stage, filter="data")
        (stage / f"jax_ocp_solvers-{SOLVER_REVISION}").rename(target)
    return target


def remove_visual_meshes(path: Path) -> None:
    model = ET.parse(path)
    visual = model.find(".//default[@class='visual']/geom")
    if visual is None or any(visual.get(key) != "0" for key in ("contype", "conaffinity")):
        raise RuntimeError("Expected a non-colliding Go2 visual class")
    for body in model.iter("body"):
        for geom in body.findall("geom[@mesh]"):
            if geom.get("class") != "visual" or geom.get("name") or body.find("inertial") is None:
                raise RuntimeError("Unexpected Go2 mesh or mesh-dependent inertia")
            body.remove(geom)
    asset = model.find("asset")
    for mesh in asset.findall("mesh"):
        asset.remove(mesh)
    if any("mesh" in element.attrib for element in model.iter()):
        raise RuntimeError("Go2 still references an omitted mesh")
    model.write(path, encoding="unicode")


def fetch_go2(source_dir: Path, solver: Path) -> None:
    target = source_dir / "mpx-source"
    if target.is_dir():
        return
    source = f"https://raw.githubusercontent.com/iit-DLSLab/mpx/{MPX_REVISION}"
    tree_url = f"https://api.github.com/repos/iit-DLSLab/mpx/git/trees/{MPX_REVISION}?recursive=1"
    tree = json.loads(download(tree_url))
    if tree["truncated"]:
        raise RuntimeError("Incomplete mpx tree")
    files = [
        node for node in tree["tree"]
        if node["type"] == "blob" and (
            node["path"] in {"LICENSE", "mpx/__init__.py", "mpx/config/__init__.py",
                             "mpx/config/config_go2.py", "mpx/data/__init__.py"}
            or node["path"].startswith("mpx/utils/")
            or node["path"] in {
                "mpx/data/go2/go2_mjx.xml", "mpx/data/go2/scene_mjx.xml"
            }
        )
    ]

    with TemporaryDirectory(dir=source_dir) as temp:
        stage = Path(temp) / "source"
        stage.mkdir()

        def get_file(node):
            path = node["path"]
            payload = download(f"{source}/{path}")
            blob = f"blob {len(payload)}\0".encode() + payload
            if hashlib.sha1(blob).hexdigest() != node["sha"]:
                raise RuntimeError(f"Downloaded bytes do not match upstream: {path}")
            output = stage / path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)
            print(f"Downloaded {path}", flush=True)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(get_file, sorted(files, key=lambda node: node["size"], reverse=True)))
        remove_visual_meshes(stage / "mpx/data/go2/go2_mjx.xml")
        shutil.copytree(solver, stage / "mpx/jax_ocp_solvers")
        (stage / "source-revisions.json").write_text(json.dumps({
            "mpx_commit": MPX_REVISION,
            "solver_commit": SOLVER_REVISION,
            "model_variant": "go2-headless-without-visual-meshes",
        }) + "\n")
        stage.rename(target)


def fetch_robots(source_dir: Path, solver: Path) -> None:
    """mpx configs, examples and utilities plus the Go2, Aliengo (SRBD) and H1 model folders."""
    target = source_dir / "mpx-full"
    if target.is_dir():
        return
    source = f"https://raw.githubusercontent.com/iit-DLSLab/mpx/{MPX_REVISION}"
    tree_url = f"https://api.github.com/repos/iit-DLSLab/mpx/git/trees/{MPX_REVISION}?recursive=1"
    tree = json.loads(download(tree_url))
    if tree["truncated"]:
        raise RuntimeError("Incomplete mpx tree")
    prefixes = ("mpx/config/", "mpx/examples/", "mpx/utils/", "mpx/data/go2/",
                "mpx/data/aliengo/", "mpx/data/unitree_h1/")
    files = [
        node for node in tree["tree"]
        if node["type"] == "blob" and (
            node["path"] in {"LICENSE", "mpx/__init__.py", "mpx/data/__init__.py"}
            or node["path"].startswith(prefixes)
        )
    ]
    with TemporaryDirectory(dir=source_dir) as temp:
        stage = Path(temp) / "source"
        stage.mkdir()

        def get_file(node):
            payload = download(f"{source}/{node['path']}")
            blob = f"blob {len(payload)}\0".encode() + payload
            if hashlib.sha1(blob).hexdigest() != node["sha"]:
                raise RuntimeError(f"Downloaded bytes do not match upstream: {node['path']}")
            output = stage / node["path"]
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(payload)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(get_file, files))
        shutil.copytree(solver, stage / "mpx/jax_ocp_solvers")
        (stage / "source-revisions.json").write_text(json.dumps({
            "mpx_commit": MPX_REVISION,
            "solver_commit": SOLVER_REVISION,
            "model_variant": "configs-examples-go2-aliengo-h1",
        }) + "\n")
        print(f"Downloaded {len(files)} mpx files for other robots", flush=True)
        stage.rename(target)


def fetch_regularized_lqr(source_dir: Path) -> None:
    """joaospinto/regularized_lqr_jax at a pinned commit, used as a vendored baseline. Its
    metadata asks for Python 3.12, so it is put on PYTHONPATH instead of being installed."""
    target = source_dir / "regularized_lqr_jax"
    if target.is_dir():
        return
    url = f"https://codeload.github.com/joaospinto/regularized_lqr_jax/tar.gz/{REGULARIZED_LQR_REVISION}"
    with TemporaryDirectory(dir=source_dir) as temp:
        stage = Path(temp)
        archive = stage / "rlqr.tar.gz"
        archive.write_bytes(download(url))
        with tarfile.open(archive) as tar:
            tar.extractall(stage, filter="data")
        tree = stage / f"regularized_lqr_jax-{REGULARIZED_LQR_REVISION}"
        (tree / "source-revisions.json").write_text(json.dumps({"commit": REGULARIZED_LQR_REVISION}) + "\n")
        tree.rename(target)


def main() -> None:
    source_dir = Path(__file__).resolve().parents[1] / "data/upstream"
    source_dir.mkdir(parents=True, exist_ok=True)
    osqp = source_dir / "osqp-mpc-v1.0.0.rst"
    if not osqp.is_file():
        osqp.write_bytes(download(OSQP_URL))
    solver = fetch_solver(source_dir)
    fetch_go2(source_dir, solver)
    fetch_robots(source_dir, solver)
    fetch_regularized_lqr(source_dir)
    print(f"Sources ready in {source_dir}")


if __name__ == "__main__":
    main()
