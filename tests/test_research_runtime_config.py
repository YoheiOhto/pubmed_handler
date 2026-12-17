"""Test configuration and seed metadata with local fixtures."""

import hashlib
import importlib.util
from pathlib import Path
import random
import sys
import unittest
from unittest import mock

try:
    from lib.research_runtime import ConfigError, check_upstream, expand_variables, load_config, seed_everything
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "research" / "runtime"))
    from research_runtime import ConfigError, check_upstream, expand_variables, load_config, seed_everything

try:
    from tests.temp_paths import temporary_directory
except ModuleNotFoundError:
    # The standalone distribution copies the test without env's fixture helpers.
    import os
    import tempfile

    def temporary_directory() -> tempfile.TemporaryDirectory[str]:
        return tempfile.TemporaryDirectory(dir=os.path.realpath(tempfile.gettempdir()))


class ConfigTest(unittest.TestCase):
    def setUp(self):
        temp = temporary_directory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_json_hashes(self):
        path = self.root / "config.json"
        raw = '{"label": "猫", "checkpoint": "${ROOT}/model"}\n'.encode()
        path.write_bytes(raw)
        cfg = load_config(path, {"ROOT": "/models"})
        self.assertEqual(cfg.data, {"label": "猫", "checkpoint": "/models/model"})
        self.assertEqual(cfg.path, str(path))
        self.assertEqual(cfg.sha256, hashlib.sha256(raw).hexdigest())
        canonical = '{"checkpoint":"/models/model","label":"猫"}'.encode()
        self.assertEqual(cfg.expanded_sha256, hashlib.sha256(canonical).hexdigest())
        self.assertEqual(load_config(path, {}, expand=False).data["checkpoint"], "${ROOT}/model")

    def test_expansion(self):
        value = {"nested": ["$X", "${X}/$$X", 7, False, None, {"$X": "$Y"}]}
        self.assertEqual(
            expand_variables(value, {"X": "path", "Y": "$X"}),
            {"nested": ["path", "path/$X", 7, False, None, {"$X": "$X"}]},
        )
        self.assertEqual(value["nested"][0], "$X")

    def test_undefined_variable_identifies_key(self):
        with self.assertRaisesRegex(ConfigError, r"MODEL.*upstream\.checkpoints\[0\]"):
            expand_variables({"upstream": {"checkpoints": ["$MODEL"]}}, {})

    def test_top_level_must_be_mapping(self):
        path = self.root / "config.json"
        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "must be a mapping"):
            load_config(path, {})

    @unittest.skipUnless(importlib.util.find_spec("yaml"), "PyYAML is unavailable")
    def test_yaml_load(self):
        path = self.root / "config.yml"
        path.write_text("checkpoint: $ROOT/model\n", encoding="utf-8")
        self.assertEqual(load_config(path, {"ROOT": "/models"}).data, {"checkpoint": "/models/model"})

    def test_yaml_without_pyyaml(self):
        path = self.root / "config.yaml"
        path.write_text("seed: 0\n", encoding="utf-8")
        with mock.patch.dict(sys.modules, {"yaml": None}):
            with self.assertRaisesRegex(ConfigError, "PyYAML is required"):
                load_config(path, {})

    def test_upstream_paths(self):
        present = self.root / "$checkpoint"
        present.touch()
        config = expand_variables({
            "upstream": {
                "present": "$FILE",
                "generated": [str(self.root / "missing")],
                "reference": "experiment_name",
            },
            "upstream_expected_missing": ["generated"],
        }, {"FILE": str(present)})
        self.assertEqual(check_upstream(config), {
            "present": ["present"],
            "missing": [],
            "expected_missing": ["generated[0]"],
        })
        with self.assertRaisesRegex(ConfigError, r"upstream\.generated\[0\]"):
            check_upstream({"upstream": config["upstream"]})

    def test_bare_expanded_upstream_value_is_still_checked(self):
        config = expand_variables({"upstream": {"model": "$MODEL"}}, {"MODEL": ""})
        with self.assertRaisesRegex(ConfigError, r"upstream\.model"):
            check_upstream(config)


class SeedTest(unittest.TestCase):
    def test_stdlib_only(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        with mock.patch("os.environ", {"PYTHONHASHSEED": "11"}), \
                mock.patch("importlib.import_module", side_effect=ImportError("fixture")):
            record = seed_everything(17, deterministic=True)
        self.assertEqual(record, {
            "seed": 17,
            "deterministic": True,
            "seeded": ["random"],
            "skipped": {"numpy": "Import failed: fixture", "torch": "Import failed: fixture"},
            "pythonhashseed": "11",
        })
        self.assertEqual(random.random(), random.Random(17).random())

    def test_invalid_seeds(self):
        for seed in (-1, 2**32, 1.5, "3", True):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                seed_everything(seed)

    def test_optional_generators_and_determinism(self):
        numpy, torch = mock.Mock(), mock.Mock()
        torch.cuda.is_available.return_value = True
        with mock.patch("random.seed"), mock.patch("os.environ", {}) as environ, \
                mock.patch("importlib.import_module", side_effect={"numpy": numpy, "torch": torch}.__getitem__):
            record = seed_everything(0, deterministic=True)
            self.assertEqual(environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
            environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            seed_everything(2**32 - 1, deterministic=True)
            self.assertEqual(environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")
        self.assertEqual(record["seeded"], ["random", "numpy", "torch", "torch.cuda"])
        self.assertEqual(record["skipped"], {})
        self.assertIsNone(record["pythonhashseed"])
        numpy.random.seed.assert_any_call(0)
        torch.manual_seed.assert_any_call(0)
        torch.cuda.manual_seed_all.assert_any_call(0)
        torch.use_deterministic_algorithms.assert_called_with(True)
        self.assertFalse(torch.backends.cudnn.benchmark)
