"""Read the experiment networks without importing pgmpy or bundling third-party data.

The resources are pgmpy's copies of networks from https://www.bnlearn.com/bnrepository/.
The v2 experiments use the supplied graph structures with newly generated
parameters, including binary conditional distributions for Figure 2.
"""

import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.request import urlopen
from zipfile import ZipFile

import networkx as nx


_WHEEL = (
    "https://files.pythonhosted.org/packages/0f/99/"
    "21be371103f6c690eb8653c1624bf1c015ab3a02f4f56da973c7b3c521b8/"
    "pgmpy-1.0.0-py3-none-any.whl"
)
_WHEEL_SHA256 = "7bec23b5507a466a612c19e93ce4b43f156c1293120ef53cf83797ba100c3d29"
_MODELS = "pgmpy/utils/example_models"
_GAUSSIAN = {"ecoli70", "magic-niab", "magic-irri", "arth150"}

# SHA-256 of decompressed resources with LF endings, common to pgmpy 1.0.0 and 1.1.0.
_SHA256 = {
    "asia": "9f770c96940dc4d860b581602120790ac538983b30b28d38631b8184dc7b5f89",
    "survey": "3698ccc0f1f74b9f935617d91989e4cdb39edb5360b558216af64047fc88b3b0",
    "insurance": "39f9e706e9208e720a55a98b6811188b33a7292335a53373a9343a0c7065dab4",
    "pathfinder": "2c67a693139b417067d895077aa00b8610a97eadf8a6fbae544631729a7a6f24",
    "mildew": "bc1cf6af78a9b289249b6805a65f83af8be9a742aca5d789188d4737b80cfd9b",
    "child": "432c22e661cd0e8235c8d95599ac22ccc261002459f5c4e6e7235b057908fe6e",
    "alarm": "701e6c561f71b55669070c29614f0724b761289aa2c4a35bcc97b638ee881fa2",
    "hailfinder": "cf09960af33dd643771c61e23a89c7815448047f335ffa9ba7d57359bc755548",
    "hepar2": "d70ffdcc3b698235002898344c98d9645beb277969f29ba7af6f11d7db3f16cc",
    "win95pts": "14d2195e0c4613e0beb1f06e9199c8cd39a1154171a215c38b47c0fd773d0b36",
    "pigs": "1d474376703784f755048daa0fd1ce0be89b5676254e08256c3424e3e4caf805",
    "ecoli70": "e3cfe98302c885deb4f13f012e9209b03ef803e718ba7ca666fb09324b2ad921",
    "magic-niab": "1694a2ccae07a5cee0a1fa9e3131f3f2d552a79c825fddecfaa996624e629d6d",
    "magic-irri": "d592e1ed92ae08d8f7152cc8cfc607089b1f19680b4df79377166bf7dd561338",
    "arth150": "96e141aa767bb2556aea2eabb835603a286d951e95646f8ae0197d679acd551a",
}


def _filename(name):
    if name not in _SHA256:
        raise ValueError(f"Unknown experiment network {name!r}")
    return name + (".json" if name in _GAUSSIAN else ".bif.gz")


def _verified(name, raw):
    payload = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != _SHA256[name]:
        raise ValueError(f"Unexpected data for {name}. Check the source and version.")
    return payload.decode("utf-8")


def _resource(name, data_dir):
    filename = _filename(name)
    cached = Path("data") / filename
    if data_dir is None and (cached.is_file() or
                             (cached.suffix == ".gz" and cached.with_suffix("").is_file())):
        data_dir = cached.parent
    if data_dir is None:
        try:
            data_dir = distribution("pgmpy").locate_file(_MODELS)
        except PackageNotFoundError as exc:
            raise FileNotFoundError(
                "Supply a prepared data directory or install pgmpy 1.0.0 or 1.1.0"
            ) from exc
    path = Path(data_dir) / filename
    if path.suffix == ".gz" and path.with_suffix("").is_file():
        path = path.with_suffix("")
    raw = path.read_bytes()
    return _verified(name, gzip.decompress(raw) if path.suffix == ".gz" else raw)


def prepare_data(data_dir="data") -> Path:
    """Cache only the 15 network files from a verified wheel, without executing it."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    missing = []
    for name in _SHA256:
        try:
            _resource(name, root)
        except FileNotFoundError:
            missing.append(name)
    if missing:
        with urlopen(_WHEEL, timeout=60) as response:
            wheel = response.read()
        if hashlib.sha256(wheel).hexdigest() != _WHEEL_SHA256:
            raise ValueError("Unexpected pgmpy wheel checksum")
        with ZipFile(BytesIO(wheel)) as archive:
            for name in missing:
                filename = _filename(name)
                raw = archive.read(f"{_MODELS}/{filename}")
                _verified(name, gzip.decompress(raw) if filename.endswith(".gz") else raw)
                with (root / filename).open("xb") as out:
                    out.write(raw)
    return root


def read_bif(name: str, data_dir=None) -> str:
    """Return verified text, preserving original state names and CPTs."""
    if name in _GAUSSIAN:
        raise ValueError(f"{name} is a Gaussian network")
    return _resource(name, data_dir)


def load_graph(name: str, data_dir=None) -> nx.DiGraph:
    """Use an explicit directory, otherwise look under ./data then installed pgmpy."""
    graph = nx.DiGraph()
    if name in _GAUSSIAN:
        model = json.loads(_resource(name, data_dir))
        graph.add_edges_from(model["arcs"])
        graph.add_nodes_from(model["nodes"])
    else:
        # These patterns are specific to the pinned BIF resources, not a general parser.
        text = read_bif(name, data_dir)
        graph.add_nodes_from(re.findall(r"variable\s+([^\s{}]+)\s*\{", text))
        for family in re.findall(r"probability\s*\(([^)]*)\)\s*\{", text):
            node, *parents = re.split(r"\s*[|,]\s*", family.strip())
            graph.add_edges_from((p, node) for p in parents)
    if not graph or not nx.is_directed_acyclic_graph(graph):
        raise ValueError(f"Invalid DAG for {name}")
    return graph
