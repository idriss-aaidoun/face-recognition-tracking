"""Download contract checks; the live check is explicitly opt-in."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_download, hf_hub_url

from src.data.download import main, REPO_ID, REVISION, REQUIRED_FILES
from src.data.explore import inspect_list


class DownloadTests(unittest.TestCase):
    def test_pinned_download_and_required_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "source"

            def download(**kwargs):
                self.assertEqual(kwargs["repo_id"], REPO_ID)
                self.assertEqual(kwargs["revision"], REVISION)
                self.assertEqual(set(kwargs["allow_patterns"]), set(REQUIRED_FILES))
                self.assertTrue(kwargs["token"])
                for name in REQUIRED_FILES:
                    path = Path(kwargs["local_dir"]) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"fixture download")

            with patch("sys.argv", ["download", "--output-dir", str(output)]), \
                 patch("src.data.download.get_token", return_value="test-token"), \
                 patch("src.data.download.snapshot_download", side_effect=download) as fetch:
                main()
            self.assertEqual(fetch.call_count, 1)
            self.assertTrue(all((output / name).is_file() for name in REQUIRED_FILES))

    def test_missing_login_does_not_start_download(self):
        with patch("sys.argv", ["download"]), \
             patch("src.data.download.get_token", return_value=None), \
             patch("src.data.download.snapshot_download") as fetch:
            with self.assertRaisesRegex(SystemExit, "hf auth login"):
                main()
            fetch.assert_not_called()

    def test_incomplete_download_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name in REQUIRED_FILES:
                path = output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            # Alignment cannot run without this archive.
            (output / "meta/bb_landmark.tar.gz").write_bytes(b"")
            with patch("sys.argv", ["download", "--output-dir", str(output)]), \
                 patch("src.data.download.get_token", return_value="test-token"), \
                 patch("src.data.download.snapshot_download"):
                with self.assertRaisesRegex(RuntimeError, "bb_landmark"):
                    main()

    @unittest.skipUnless(os.environ.get("RUN_DATASET_NETWORK_TEST") == "1",
                         "Opt-in live dataset access check; requires network and hf auth login")
    def test_live_dataset_access(self):
        token = get_token()
        self.assertTrue(token, "Run hf auth login first")
        # HEAD requests verify access to the large archives without downloading them.
        for name in REQUIRED_FILES:
            url = hf_hub_url(REPO_ID, name, repo_type="dataset", revision=REVISION)
            metadata = get_hf_file_metadata(url, token=token, timeout=20)
            self.assertGreater(metadata.size, 0, name)
            self.assertEqual(metadata.commit_hash, REVISION)
        with tempfile.TemporaryDirectory() as directory:
            path = hf_hub_download(REPO_ID, "meta/test_list.txt", repo_type="dataset",
                                   revision=REVISION, token=token, local_dir=directory)
            report, counts = inspect_list(path)
            self.assertEqual(report["unique_image_paths"], 169396)
            self.assertEqual(report["invalid_lines"], 0)
            self.assertEqual(len(counts), 500)


if __name__ == "__main__":
    unittest.main()
