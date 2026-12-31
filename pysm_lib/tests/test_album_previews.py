"""Regression checks for the album profile shared across script processes."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

from PIL import Image
from psd_tools import PSDImage
from PySide6.QtWidgets import QApplication

from pysm_lib.psd_decoder import decode_psd
from pysm_lib.pysm_image_cache import AlbumPreviewCache, AlbumPreviewQueue, AsyncImageLoader


class AlbumPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = AlbumPreviewCache(self.root)
        self.loader = AsyncImageLoader(self.cache, max_threads=1)
        self.queue = AlbumPreviewQueue(self.loader, self.cache)
        self.progress = []
        self.queue.progress.connect(lambda *args: self.progress.append(args))
        self.files = [self.root / f"PH_{num:06}.jpg" for num in range(5)]
        for path in self.files:
            Image.new("RGB", (60, 40), "blue").save(path)

    def wait(self, condition):
        limit = time.monotonic() + 5
        while not condition() and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(0.002)
        self.assertTrue(condition())

    def drain(self):
        self.wait(lambda: self.loader.is_idle and self.queue.is_idle)

    def tearDown(self):
        self.queue.cancel()
        self.loader.cancel_all()
        self.drain()
        self.loader.wait_for_done()

    def test_dedup_cache_reuse_change_and_repair(self):
        psd = self.root / "Кадр.psd"
        PSDImage.new("RGB", (2000, 1000)).save(psd)
        files = [psd, self.files[1], psd]
        self.queue.prepare(files)
        self.drain()
        self.assertEqual(self.progress[0], (0, 2, 0))
        self.assertEqual(self.cache.stats.source_decodes, 2)
        cache = AlbumPreviewCache(self.root)
        images = []
        self.loader.imageReady.connect(lambda r: images.append(r.image))
        cache.submit(self.loader, psd, "catalog")
        self.drain()
        self.assertEqual(images[0].size().toTuple(), (1600, 800))
        self.assertEqual(cache.stats.disk_hits, 1)
        self.assertEqual(cache.stats.source_decodes, 0)
        self.progress.clear()
        self.queue.prepare(files)
        self.drain()
        self.assertFalse(self.progress)
        Image.new("RGB", (400, 300)).save(self.files[1])
        self.queue.prepare(files)
        self.drain()
        self.assertEqual(self.progress[0], (0, 1, 1))
        self.assertEqual(self.cache.stats.source_decodes, 3)
        key = cache.key_for(cache.request_for(psd))
        derivative = cache._cache.disk.path_for(key, ".jpg")
        derivative.write_bytes(b"broken")
        self.queue.prepare(files)
        self.drain()
        self.assertTrue(derivative.read_bytes().startswith(b"\xff\xd8"))

    def test_missing_file_during_preparation_does_not_stall_queue(self):
        missing = self.files[1]
        results = []
        self.loader.imageReady.connect(results.append)
        check = self.cache.needs_preview

        def remove_after_check(path):
            needed = check(path)
            if path == missing:
                path.unlink()
            return needed

        with patch.object(self.cache, "needs_preview", side_effect=remove_after_check), \
                self.assertLogs("pysm_lib.gui.image_cache.album", "WARNING"):
            self.queue.prepare([missing, self.files[0]])
            self.drain()
        self.assertEqual(len(results), 2)
        self.assertTrue(any(r.image.isNull() and missing.name in r.error for r in results))
        self.assertFalse(self.cache.needs_preview(self.files[0]))

    def test_priority_join_and_cancellation(self):
        release = Event()
        calls = []
        original = self.cache._decode_source

        def decode(request):
            calls.append(request.source)
            release.wait(4)
            return original(request)

        with patch.object(self.cache, "_decode_source", side_effect=decode):
            self.queue.prepare(self.files)
            try:
                self.wait(lambda: len(calls) == 1)
                self.cache.submit(self.loader, self.files[0], "first")
                self.cache.submit(self.loader, self.files[-1], "clicked")
                self.assertEqual(self.loader.stats.coalesced, 1)
            finally:
                release.set()
            self.drain()
            self.assertEqual(calls[:2], [self.files[0], self.files[-1]])
            self.assertEqual(len(calls), len(self.files))

    def test_cancel_queued_jobs_and_keep_user_subscription(self):
        release = Event()
        running = Event()
        original = self.cache._decode_source

        def decode(request):
            running.set()
            release.wait(4)
            return original(request)

        with patch.object(self.cache, "_decode_source", side_effect=decode):
            self.queue.prepare(self.files)
            try:
                self.wait(running.is_set)
                self.cache.submit(self.loader, self.files[0], "clicked")
                self.queue.cancel()
            finally:
                release.set()
            self.drain()
            self.assertEqual(self.cache.stats.source_decodes, 1)

    def test_changed_source_during_decode_is_not_published(self):
        path = self.files[0]
        original = self.cache._decode_source

        def change(request):
            image = original(request)
            Image.new("RGB", (300, 400)).save(path)
            return image

        with patch.object(self.cache, "_decode_source", side_effect=change):
            self.assertTrue(self.cache.load(self.cache.request_for(path), persist=True).isNull())
        self.assertEqual(self.cache.stats.disk_writes, 0)
        self.assertEqual(self.cache.stats.memory_items, 0)

    def test_disk_failure_does_not_block_preview(self):
        with patch.object(self.cache._cache.disk, "write_bytes", side_effect=PermissionError("denied")), \
             self.assertLogs("pysm_lib.gui.image_cache.qt_cache", level="WARNING") as output:
            self.queue.prepare(self.files)
            self.drain()
        self.assertEqual(len(output.records), 1)
        self.assertEqual(self.cache.stats.memory_items, len(self.files))

    def test_only_known_metadata_is_suppressed(self):
        log = logging.getLogger("psd_tools.psd.tagged_blocks")
        path = self.root / "frame.psd"
        PSDImage.new("RGB", (40, 60)).save(path)
        original = PSDImage.open

        def read(stream):
            log.warning("Unknown key: b'TlpD'")
            log.info("Unknown tagged block: b'TlpD', ...")
            log.warning("Unknown key: b'NEXT'")
            log.error("Unknown key: b'TlpD'")
            return original(stream)

        with self.assertLogs(log, "INFO") as output, patch.object(PSDImage, "open", side_effect=read):
            decode_psd(path)
            log.warning("Unknown key: b'TlpD'")
        self.assertEqual([r.levelname for r in output.records], ["WARNING", "ERROR", "WARNING"])
        self.assertIn("NEXT", output.records[0].message)

    def test_caim_warning_is_filtered_only_during_psd_read(self):
        from psd_tools.psd.tagged_blocks import MetadataSetting

        log = logging.getLogger("psd_tools.psd.tagged_blocks")
        path = self.root / "metadata.psd"
        PSDImage.new("RGB", (40, 60)).save(path)
        original = PSDImage.open
        metadata = MetadataSetting(key=b"caiM", data=b"opaque").tobytes()

        def read(stream):
            self.assertEqual(MetadataSetting.frombytes(metadata).data, b"opaque")
            log.warning("Unknown metadata key b'NEXT'")
            log.error("Unknown metadata key b'caiM'")
            return original(stream)

        with self.assertLogs(log, "WARNING") as output, patch.object(PSDImage, "open", side_effect=read):
            self.assertEqual(decode_psd(path).size, (40, 60))
            MetadataSetting.frombytes(metadata)
        self.assertEqual(
            [(record.levelname, record.message) for record in output.records],
            [
                ("WARNING", "Unknown metadata key b'NEXT'"),
                ("ERROR", "Unknown metadata key b'caiM'"),
                ("WARNING", "Unknown metadata key b'caiM'"),
            ],
        )
