"""Offline ZIP fixtures plus an opt-in real annotation download."""

import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile, ZipInfo

from huggingface_hub import get_hf_file_metadata, hf_hub_url

from src.data import download_widerface as wider
from tests.test_data_pipeline import run_cli


class WiderFaceDownloadTests(unittest.TestCase):
    def test_download_extract_and_notebook_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            upstream = root / "upstream"
            upstream.mkdir()
            with ZipFile(upstream / "wider_face_split.zip", "w") as archive:
                for split in ("train", "val"):
                    archive.writestr(f"wider_face_split/wider_face_{split}_bbx_gt.txt",
                                     "0--Parade/face.jpg\n1\n1 2 10 20 0 0 0 0 0 0\n")
            for split in ("train", "val"):
                with ZipFile(upstream / f"WIDER_{split}.zip", "w") as archive:
                    archive.writestr(f"WIDER_{split}/images/0--Parade/face.jpg", b"fixture image")
            hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in upstream.iterdir()}

            def fetch(**kwargs):
                self.assertEqual(kwargs["repo_id"], wider.REPO_ID)
                self.assertEqual(kwargs["revision"], wider.REVISION)
                self.assertFalse(kwargs["token"])
                target = Path(kwargs["local_dir"]) / kwargs["filename"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(upstream / target.name, target)
                return str(target)

            output = root / "data/raw/wider_face"
            args = ["--archive-dir", root / "data/source/wider_face", "--output-dir", output]
            with patch.object(wider, "SHA256", hashes), \
                 patch.object(wider, "EXPECTED_IMAGES", {"train": 1, "val": 1}), \
                 patch.object(wider, "hf_hub_download", side_effect=fetch) as download:
                run_cli(wider.main, *args, "--annotations-only")
                self.assertEqual(download.call_count, 1)
                self.assertFalse((output / "WIDER_train").exists())
                run_cli(wider.main, *args)
                self.assertEqual(download.call_count, 4)
                for split in ("train", "val"):
                    self.assertTrue((output / f"WIDER_{split}/images/0--Parade/face.jpg").is_file())
                run_cli(wider.main, *args)
                (output / "WIDER_val/images/0--Parade/face.jpg").unlink()
                with self.assertRaisesRegex(RuntimeError, "missing"):
                    wider.validate_layout(output)

    def test_bad_checksum_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.zip"
            path.write_bytes(b"not the official archive")
            with patch.object(wider, "hf_hub_download", return_value=str(path)):
                with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                    wider.download_archive("WIDER_train.zip", directory)

    def test_unsafe_zip_paths_and_links_rejected(self):
        for name in ("../escape.txt", "/escape.txt", "C:/escape.txt", "..\\escape.txt", "link"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "unsafe.zip"
                info = ZipInfo(name)
                if name == "link":
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                with ZipFile(path, "w") as archive:
                    archive.writestr(info, b"outside")
                with self.assertRaisesRegex(ValueError, "Unsafe ZIP entry"):
                    wider.extract_zip(path, root / "extracted")
                self.assertFalse((root / "escape.txt").exists())

    def test_bad_crc_preserves_existing_output_and_removes_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "corrupt.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("file.txt", b"original contents")
            path.write_bytes(path.read_bytes().replace(b"original contents", b"modified contents"))
            output = root / "output"
            output.mkdir()
            (output / "file.txt").write_bytes(b"keep existing output")
            with self.assertRaises(BadZipFile):
                wider.extract_zip(path, output)
            self.assertEqual((output / "file.txt").read_bytes(), b"keep existing output")
            self.assertFalse((output / "file.txt.partial").exists())

    @unittest.skipUnless(os.environ.get("RUN_WIDERFACE_NETWORK_TEST") == "1",
                         "Opt-in live WIDER FACE access and annotation extraction check")
    def test_live_archive_access_and_annotation_download(self):
        for name, checksum in wider.SHA256.items():
            url = hf_hub_url(wider.REPO_ID, f"data/{name}", repo_type="dataset", revision=wider.REVISION)
            metadata = get_hf_file_metadata(url, token=False, timeout=20)
            self.assertEqual(metadata.commit_hash, wider.REVISION)
            self.assertEqual(metadata.etag, checksum)
            self.assertGreater(metadata.size, 0)
        with tempfile.TemporaryDirectory() as directory:
            run_cli(wider.main, "--archive-dir", Path(directory) / "archives",
                    "--output-dir", Path(directory) / "raw", "--annotations-only")


if __name__ == "__main__":
    unittest.main()
