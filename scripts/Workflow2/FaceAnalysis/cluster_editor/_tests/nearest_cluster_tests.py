"""Проверки ближайшего кластера на синтетических векторах двух съёмок."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _lib.data_models import Face, ImageRecord
from _lib.nearest_cluster import NearestClusterFinder
from _lib.similar_faces import FaceEmbeddingIndex


def make_face(slot, student_id=None, label=None, *, manual=False, reference=False):
    extra = {}
    if manual:
        extra.update(manual_person_cluster=True, matched_portrait_cluster_label=label)
    if reference:
        extra['is_reference'] = True
    return Face(
        bbox=[0, 0, 10, 10], student_id=student_id, face_index=slot,
        cluster_label=label if reference else None, extra_data=extra,
    )


def make_record(name, faces, kind="group"):
    return ImageRecord(name, faces, (100, 100), face_count=len(faces), image_type=kind)


def write_embeddings(root, vectors, addresses):
    directory = root / "_Embeddings"
    directory.mkdir(parents=True)
    np.save(directory / "faces_embeddings.npy", vectors)
    (directory / "faces_index.json").write_text(json.dumps(addresses), encoding="utf-8")
    return directory


class NearestClusterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        working, reference = root / "STREET", root / "SCHOOL"
        embeddings_dir = write_embeddings(
            working, [[0., 1.], [1., 0.], [0., 1.], [1., 0.], [0., 1.]],
            {"g.jpg": [0, 1], "manual.jpg": [2, 3], "extra.jpg": [4]},
        )
        write_embeddings(reference, [[0.8, 0.6]], {"p.jpg": [0]})
        self.target = make_face(1)
        self.saved = {"cluster_label": 4, "distance": 0.2}
        self.target.extra_data['nearest_portrait_candidate'] = self.saved
        manual_face = make_face(1, "A7K3-S001", 9, manual=True)
        self.manager = SimpleNamespace(
            reference_dir=reference, working_dir=working, embeddings_dir=embeddings_dir,
            records={
                "g.jpg": make_record("g.jpg", [self.target, make_face(0)]),
                "manual.jpg": make_record("manual.jpg", [make_face(0), manual_face]),
                "p.jpg": make_record("p.jpg", [make_face(0, "A7K3-S002", 4, reference=True)], "portrait"),
            },
        )
        self.index = FaceEmbeddingIndex()
        self.finder = NearestClusterFinder()

    def find(self):
        return self.finder.find(self.manager, self.index, "g.jpg", 0)

    def test_new_manual_cluster_is_closest_without_replacing_saved_candidate(self):
        self.assertEqual(self.find(), {
            "cluster_label": 9, "student_id": "A7K3-S001", "distance": 0.0, "manual": True,
        })
        self.assertEqual(self.target.extra_data, {'nearest_portrait_candidate': self.saved})

    def test_addition_and_removal_of_manual_samples_updates_the_result(self):
        self.assertEqual(self.find()["cluster_label"], 9)
        extra = make_face(0, "A7K3-S001", 9, manual=True)
        self.manager.records["extra.jpg"] = make_record("extra.jpg", [extra])
        result = self.find()
        self.assertEqual(result["cluster_label"], 4)
        self.assertFalse(result["manual"])
        self.assertAlmostEqual(result["distance"], 0.2)
        extra.extra_data.clear()
        self.assertEqual(self.find()["cluster_label"], 9)

    def test_manual_cluster_is_not_suggested_twice_on_same_photo(self):
        other = self.manager.records["g.jpg"].faces[1]
        other.student_id = "A7K3-S001"
        other.extra_data.update(manual_person_cluster=True, matched_portrait_cluster_label=9)
        self.assertIsNone(self.find())

    def test_manual_cluster_works_without_saved_candidate(self):
        self.target.extra_data.clear()
        self.assertEqual(self.find()["cluster_label"], 9)
