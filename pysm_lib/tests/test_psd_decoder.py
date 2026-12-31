"""Exercise actual PSD documents without a running GUI or user files."""

from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from psd_tools import PSDImage

from pysm_lib.pysm_image_cache import ImageRequest, QtImageCache, decode_psd, psd_size


class PsdTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "кадр.PSD"
        PSDImage.new("RGB", (120, 80), color=(255, 0, 0)).save(self.path)
        self.cache = QtImageCache(self.root / "cache", 1024 * 1024)

    def test_preview_export_and_disk(self):
        self.assertEqual(psd_size(self.path), (120, 80))
        self.assertEqual(self.cache.source_size(self.path), (120, 80))
        with patch("pysm_lib.psd_decoder._thumbnail", return_value=Image.new("RGB", (60, 40), "blue")):
            req = ImageRequest(self.path, (30, 30))
            image = self.cache.load(req, persist=True)
            self.assertEqual(image.size().toTuple(), (30, 20))
            self.assertEqual(image.pixelColor(0, 0).blue(), 255)
            self.assertEqual(decode_psd(self.path, export_rgb=True).size, (120, 80))
            self.assertEqual(decode_psd(self.path, preview_size=(90, 60)).size, (120, 80))
        other = QtImageCache(self.root / "cache", 1024 * 1024)
        self.assertEqual(other.load(req, persist=True).convertToFormat(image.format()), image)
        self.assertEqual(other.stats.disk_hits, 1)
        self.path.write_bytes(b"bad")
        self.assertTrue(other.load(req, persist=True).isNull())
        self.assertEqual(other.source_size(self.path), (0, 0))

    def test_embedded_thumbnail_without_loading_layers(self):
        from psd_tools.constants import Resource
        from psd_tools.psd.image_resources import ImageResource, ThumbnailResource

        data = BytesIO()
        Image.new("RGB", (60, 40), "blue").save(data, "JPEG")
        doc = PSDImage.open(self.path)
        doc.image_resources[Resource.THUMBNAIL_RESOURCE] = ImageResource(
            key=Resource.THUMBNAIL_RESOURCE,
            data=ThumbnailResource(fmt=1, width=60, height=40, row=180,
                                   total_size=7200, bits=24, planes=1, data=data.getvalue()),
        )
        doc.save(self.path)
        with patch.object(PSDImage, "open", side_effect=AssertionError("Read layers")):
            thumb = decode_psd(self.path, preview_size=(60, 40))
            self.assertGreater(thumb.getpixel((0, 0))[2], 240)
        self.assertEqual(decode_psd(self.path, export_rgb=True).size, (120, 80))

    def test_alpha_and_scaling(self):
        PSDImage.new("RGBA", (80, 40), color=(255, 255, 255, 127)).save(self.path)
        for mode, size in (("fit", (30, 15)), ("stretch", (30, 30)), ("fill", (30, 30))):
            image = self.cache.load(ImageRequest(self.path, (30, 30), mode=mode))
            self.assertEqual(image.size().toTuple(), size)
            self.assertEqual(image.pixelColor(0, 0).alpha(), 127)

    def test_psb_and_crop(self):
        path = self.root / "test.psb"
        doc = PSDImage.open(self.path)
        doc._record.header.version = 2
        doc.save(path)
        self.assertEqual(decode_psd(path).size, (120, 80))
        for mode in ("stretch", "fill", "fit"):
            req = ImageRequest(path, (20, 20), mode=mode, crop=(0, 0, 0.5, 0.75))
            self.assertEqual(self.cache.load(req).size().toTuple(), (20, 20))

    def test_missing_composite(self):
        with patch.object(PSDImage, "topil", return_value=None):
            with self.assertRaises(ValueError):
                decode_psd(self.path, export_rgb=True)
            self.assertTrue(self.cache.load(ImageRequest(self.path, (50, 50))).isNull())
