"""Регрессии контекста локаций и порядка лиц в панели matches."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_cluster_editor
from run_cluster_editor import MainWindow, _resolve_images_dir
from _lib.data_models import Face


def _face(matched_cluster: int | None) -> Face:
    face = Face([0, 0, 10, 10])
    if matched_cluster is not None:
        face.extra_data["matched_portrait_cluster_label"] = matched_cluster
    return face


class LocationContextContractTests(unittest.TestCase):
    def test_filter_settings_use_structured_key_and_keep_other_mode_threshold(self):
        context = SimpleNamespace(get_structured=mock.Mock(return_value={'similarity_distance': 0.24}),
                                  set_structured=mock.Mock(), set=mock.Mock())
        window = SimpleNamespace(
            filter_manager=SimpleNamespace(capture_settings=lambda: {'filter_gender': 'male'}),
            win_state_var_name='', _stop_loader=mock.Mock(), _cancel_cluster_cover_requests=mock.Mock(),
            image_pipeline=SimpleNamespace(shutdown=mock.Mock()), _log_final_report=mock.Mock(),
        )
        event = SimpleNamespace(accept=mock.Mock())
        with mock.patch.object(run_cluster_editor, 'IS_MANAGED_RUN', True), \
             mock.patch.object(run_cluster_editor, 'pysm_context', context):
            MainWindow._finalize_close(window, event)
        context.get_structured.assert_called_once_with('sys_script_settings.claster_editor.filters', {})
        context.set_structured.assert_called_once_with('sys_script_settings.claster_editor.filters',
            {'similarity_distance': 0.24, 'filter_gender': 'male'})
        context.set.assert_not_called()
        event.accept.assert_called_once()

    def test_location_context_is_saved_with_structured_dot_key(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window.mode = "location"
        window.photo_session = "SCHOOL"
        window.data_manager = SimpleNamespace(
            last_error="",
            get_location_covers_dict=lambda: {"group_photo_01": "IMG_000001.jpg"},
        )
        context = SimpleNamespace(set_structured=mock.Mock(), set=mock.Mock())

        with mock.patch.object(run_cluster_editor, "IS_MANAGED_RUN", True):
            with mock.patch.object(run_cluster_editor, "pysm_context", context):
                self.assertTrue(MainWindow._update_pysm_context(window))

        context.set_structured.assert_called_once_with(
            "sys_location_name.SCHOOL",
            {
                "group_photo_01": "IMG_000001.jpg",
                "portrait_A6": "",
                "portrait_A5": "",
                "portrait_A4": "",
            },
        )
        context.set.assert_not_called()


class FacePanelOrderTests(unittest.TestCase):
    def test_group_face_info_uses_match_instead_of_old_portrait_cluster(self):
        face = Face([0, 0, 10, 10], cluster_label=9,
                    extra_data={'matched_portrait_cluster_label': 2, 'match_distance': 0.12})
        photo_item = SimpleNamespace(data=lambda _: {'filename': 'photo.jpg'})
        window = SimpleNamespace(
            mode='matches', image_list_widget=SimpleNamespace(currentItem=lambda: photo_item),
            data_manager=SimpleNamespace(records={'photo.jpg': SimpleNamespace(faces=[face], image_type='group')},
                                         student_name=lambda _: ''),
            face_info_viewer=SimpleNamespace(setHtml=mock.Mock()),
        )
        MainWindow._on_face_item_clicked(window, SimpleNamespace(data=lambda _: 0))
        html = window.face_info_viewer.setHtml.call_args.args[0]
        self.assertIn('<b>Cluster ID:</b></td><td>2</td>', html)
        self.assertIn('0.1200', html)

    def test_error_matches_cluster_shows_unrecognized_faces_first(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window.mode = "matches"
        window.active_cluster_id = "error_matches"
        faces = [_face(4), _face(None), _face(2), _face(None)]

        ordered = MainWindow._ordered_face_panel_entries(window, faces)

        self.assertEqual([index for index, _face_obj in ordered], [1, 3, 0, 2])

    def test_portrait_cluster_shows_current_cluster_face_first(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window.mode = "matches"
        window.active_cluster_id = "4"
        faces = [_face(1), _face(None), _face(4), _face(4)]

        ordered = MainWindow._ordered_face_panel_entries(window, faces)

        self.assertEqual([index for index, _face_obj in ordered], [2, 3, 0, 1])

    def test_non_matches_mode_keeps_original_face_order(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window.mode = "location"
        window.active_cluster_id = "4"
        faces = [_face(4), _face(None), _face(1)]

        ordered = MainWindow._ordered_face_panel_entries(window, faces)

        self.assertEqual([index for index, _face_obj in ordered], [0, 1, 2])


class ImagePathResolutionTests(unittest.TestCase):
    def test_default_image_dir_uses_jpg_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            analysis_dir = Path(tmp) / "Analysis_SCHOOL"

            self.assertEqual(
                _resolve_images_dir(analysis_dir, None),
                analysis_dir / "JPG",
            )

    def test_explicit_working_image_dir_overrides_jpg_subfolder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis_dir = root / "Analysis_SCHOOL"
            explicit_dir = root / "SelectedImages"
            explicit_dir.mkdir(parents=True)
            expected_file = explicit_dir / "IMG_000001.jpg"
            expected_file.write_text("stub", encoding="utf-8")
            window = MainWindow.__new__(MainWindow)
            window.mode = "face"
            window.working_dir = analysis_dir
            window.reference_dir = analysis_dir
            window.working_images_dir = explicit_dir
            window.reference_images_dir = analysis_dir / "JPG"

            self.assertEqual(
                MainWindow._get_image_path(window, "IMG_000001.jpg"),
                expected_file,
            )

    def test_matches_reference_image_dir_is_used_as_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working_dir = root / "Analysis_Group"
            reference_dir = root / "Analysis_Portrait"
            working_images_dir = root / "WorkingImages"
            reference_images_dir = root / "ReferenceImages"
            working_images_dir.mkdir(parents=True)
            reference_images_dir.mkdir(parents=True)
            reference_file = reference_images_dir / "IMG_000002.jpg"
            reference_file.write_text("stub", encoding="utf-8")
            window = MainWindow.__new__(MainWindow)
            window.mode = "matches"
            window.working_dir = working_dir
            window.reference_dir = reference_dir
            window.working_images_dir = working_images_dir
            window.reference_images_dir = reference_images_dir
            window.reference_img_dir_override = reference_images_dir

            self.assertEqual(
                MainWindow._get_image_path(window, "IMG_000002.jpg"),
                reference_file,
            )

    def test_explicit_reference_image_dir_is_used_when_reference_dir_matches_working_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working_dir = root / "Analysis_Group"
            working_images_dir = root / "WorkingImages"
            reference_images_dir = root / "ReferenceImages"
            working_images_dir.mkdir(parents=True)
            reference_images_dir.mkdir(parents=True)
            reference_file = reference_images_dir / "IMG_000004.jpg"
            reference_file.write_text("stub", encoding="utf-8")
            window = MainWindow.__new__(MainWindow)
            window.mode = "matches"
            window.working_dir = working_dir
            window.reference_dir = working_dir
            window.working_images_dir = working_images_dir
            window.reference_images_dir = reference_images_dir
            window.reference_img_dir_override = reference_images_dir

            self.assertEqual(
                MainWindow._get_image_path(window, "IMG_000004.jpg"),
                reference_file,
            )

    def test_working_image_dir_has_priority_over_reference_image_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working_dir = root / "Analysis_Group"
            reference_dir = root / "Analysis_Portrait"
            working_images_dir = root / "WorkingImages"
            reference_images_dir = root / "ReferenceImages"
            working_images_dir.mkdir(parents=True)
            reference_images_dir.mkdir(parents=True)
            working_file = working_images_dir / "IMG_000003.jpg"
            reference_file = reference_images_dir / "IMG_000003.jpg"
            working_file.write_text("working", encoding="utf-8")
            reference_file.write_text("reference", encoding="utf-8")
            window = MainWindow.__new__(MainWindow)
            window.mode = "matches"
            window.working_dir = working_dir
            window.reference_dir = reference_dir
            window.working_images_dir = working_images_dir
            window.reference_images_dir = reference_images_dir
            window.reference_img_dir_override = reference_images_dir

            self.assertEqual(
                MainWindow._get_image_path(window, "IMG_000003.jpg"),
                working_file,
            )


if __name__ == "__main__":
    unittest.main()
