"""Regression tests for offline deployment. No network or trained models needed."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import deploy_lab as deploy


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.asset = self.root / "example.zip"
        self.key = "models/example.pt"
        self.target = self.root / self.key
        with zipfile.ZipFile(self.asset, "w") as archive:
            archive.writestr(self.key, b"model")
        self.spec = {"sha256": deploy.digest(self.asset),
                     "files": {self.key: hashlib.sha256(b"model").hexdigest()}}
        config = patch.multiple(deploy, ROOT=self.root,
                                MANIFEST={"assets": {self.asset.name: self.spec}})
        config.start()
        self.addCleanup(config.stop)

    def test_offline_install_and_repeat(self):
        deploy.install(self.root)
        self.assertEqual(self.target.read_bytes(), b"model")
        self.asset.unlink()
        with patch.object(deploy.subprocess, "run") as download:
            deploy.install(self.root)
            download.assert_not_called()

    def test_local_changes_preserved(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"mine")
        with self.assertRaises(SystemExit):
            deploy.install(self.root)
        self.assertEqual(self.target.read_bytes(), b"mine")

    def test_bad_archive(self):
        self.asset.write_bytes(b"partial")
        with self.assertRaises(SystemExit):
            deploy.install(self.root)
        self.assertFalse(self.target.exists())

    def test_bad_member(self):
        self.spec["files"][self.key] = "0" * 64
        with self.assertRaises(SystemExit):
            deploy.install(self.root)
        self.assertFalse(self.target.exists())
