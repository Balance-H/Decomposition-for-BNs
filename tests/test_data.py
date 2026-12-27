import gzip
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from bn_decomp import data


# Synthetic fixtures. Tests never need a network connection or an installed pgmpy.
_BIF = b"""network toy {}
variable x { type discrete [ 2 ] { a, b }; }
variable y { type discrete [ 2 ] { a, b }; }
probability ( x ) { table 0.5, 0.5; }
probability ( y | x ) { (a) 0.5, 0.5; (b) 0.2, 0.8; }
"""


class DataTests(unittest.TestCase):
    @patch.dict(data._SHA256, {"toy": sha256(_BIF).hexdigest()})
    def test_cache_before_package_and_explicit_directory_before_cache(self):
        files = {
            Path("data/toy.bif.gz"): gzip.compress(_BIF),
            Path("custom/toy.bif"): _BIF.replace(b"\n", b"\r\n"),
        }
        with (patch.object(Path, "is_file", lambda path: path in files),
              patch.object(Path, "read_bytes", autospec=True, side_effect=files.__getitem__),
              patch.object(data, "distribution") as package):
            graph = data.load_graph("toy")
            self.assertEqual(list(graph.edges), [("x", "y")])
            self.assertEqual(data.read_bif("toy", "custom"), _BIF.decode())
            package.assert_not_called()

    def test_missing_cache_uses_package_and_keeps_isolates(self):
        raw = b'{"arcs":[["x","y"]],"nodes":["x","y","z"]}'
        with (patch.dict(data._SHA256, {"arth150": sha256(raw).hexdigest()}),
              patch.object(Path, "is_file", return_value=False),
              patch.object(Path, "read_bytes", return_value=raw),
              patch.object(data, "distribution") as package):
            package.return_value.locate_file.return_value = Path("examples")
            graph = data.load_graph("arth150")
            package.assert_called_once_with("pgmpy")
            self.assertEqual(set(graph), {"x", "y", "z"})
            self.assertEqual(list(graph.edges), [("x", "y")])

    def test_corrupt_cache_and_unknown_names_are_rejected(self):
        with (patch.object(Path, "is_file", return_value=True),
              patch.object(Path, "read_bytes", return_value=b"corrupt"),
              patch.object(data, "distribution") as package):
            with self.assertRaisesRegex(ValueError, "Unexpected data"):
                data.load_graph("asia")
            with self.assertRaisesRegex(ValueError, "Unknown experiment network"):
                data.load_graph("../other")
            package.assert_not_called()

    @patch.dict(data._SHA256, {"toy": sha256(_BIF).hexdigest()}, clear=True)
    def test_prepare_checks_wheel_and_only_writes_requested_resource(self):
        fixture = BytesIO()
        compressed = gzip.compress(_BIF)
        with ZipFile(fixture, "w") as z:
            z.writestr("pgmpy/utils/example_models/toy.bif.gz", compressed)
            z.writestr("not-a-network", "ignored")
        raw = fixture.getvalue()
        with (patch.object(Path, "mkdir"), patch.object(Path, "is_file", return_value=False),
              patch.object(Path, "read_bytes", side_effect=FileNotFoundError),
              patch.object(Path, "open", autospec=True) as output,
              patch.object(data, "urlopen", side_effect=[BytesIO(b"bad"), BytesIO(raw)]),
              patch.object(data, "_WHEEL_SHA256", sha256(raw).hexdigest())):
            with self.assertRaisesRegex(ValueError, "wheel checksum"):
                data.prepare_data()
            output.assert_not_called()
            self.assertEqual(data.prepare_data(), Path("data"))
            output.assert_called_once_with(Path("data/toy.bif.gz"), "xb")
            output.return_value.__enter__.return_value.write.assert_called_once_with(compressed)
