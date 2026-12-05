"""Фильтрация фотографий и лиц в активном кластере."""

import math

from PySide6.QtCore import QObject


def _face_matches(face, gender, eyes, mouth, beauty, low, high):
    """Все выбранные условия должны выполняться у одного лица."""
    data = face.extra_data
    actual_gender = {"Male": "male", "Female": "female"}.get(data.get("gender_faceonnx"), "unknown")
    left, right = data.get("eye_left_state"), data.get("eye_right_state")
    if "Closed" in (left, right):
        actual_eyes = "closed"
    elif left == right == "Open":
        actual_eyes = "open"
    else:
        actual_eyes = "unknown"
    state = data.get("keypoint_analysis")
    state = state.get("mouth_state") if isinstance(state, dict) else None
    if state in ("open", "slightly_open", "wide_open"):
        actual_mouth = "open"
    elif state == "closed":
        actual_mouth = "closed"
    else:
        actual_mouth = "unknown"
    try:
        score = float(data.get("beauty_faceonnx"))
        if not math.isfinite(score):
            score = None
    except (ValueError, TypeError):
        score = None
    if gender != "any" and actual_gender != gender:
        return False
    if eyes != "any" and actual_eyes != eyes:
        return False
    if mouth != "any" and actual_mouth != mouth:
        return False
    if beauty == "unknown" and score is not None:
        return False
    if beauty == "range":
        if score is None or (low >= 0 and score < low) or (high >= 0 and score > high):
            return False
    return True


class GalleryFilterManager(QObject):
    """Управляет фильтрами галереи и проверяет полные записи фотографий."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window

    def bind_ui(self):
        w = self.window
        for combo in (w.filter_cluster_scope, w.filter_photo_type, w.filter_face_scope, w.filter_gender,
                      w.filter_eyes, w.filter_mouth, w.filter_beauty_mode):
            combo.currentIndexChanged.connect(self.apply_filters)
        for spin in (w.filter_count_min, w.filter_count_max,
                     w.filter_beauty_min, w.filter_beauty_max):
            spin.valueChanged.connect(self.apply_filters)
        w.filter_filename.textChanged.connect(self.apply_filters)
        w.btn_filter_selected_photos.toggled.connect(self.update_summary)
        w.btn_filter_album_photos.toggled.connect(self.update_summary)
        w.btn_reset_filters.clicked.connect(self.reset)
        self.update_summary()

    def active_count(self):
        w = self.window
        return sum((
            w.filter_cluster_scope.currentData() == "all",
            w.btn_filter_selected_photos.isChecked() or w.btn_filter_album_photos.isChecked(),
            w.filter_photo_type.currentData() != "any",
            bool(w.filter_filename.text().strip()),
            w.filter_count_min.value() >= 0 or w.filter_count_max.value() >= 0,
            w.filter_gender.currentData() != "any",
            w.filter_eyes.currentData() != "any",
            w.filter_mouth.currentData() != "any",
            w.filter_beauty_mode.currentData() != "any",
        ))

    def update_summary(self, *args):
        w = self.window
        count = self.active_count()
        w.filter_tabs.setTabText(1, f"Фильтры ({count})" if count else "Фильтры")
        source = (w.btn_filter_selected_photos if w.btn_filter_selected_photos.isChecked()
                  else w.btn_filter_album_photos if w.btn_filter_album_photos.isChecked()
                  else None)
        w.filter_source_status.setText(source.toolTip() if source else "Все фотографии")
        if w.filter_face_scope.currentData() == "cluster" and not str(w.active_cluster_id).isdigit():
            w.filter_scope_status.setText("Для этого кластера проверка конкретного лица недоступна.")
        else:
            w.filter_scope_status.clear()
        enabled = w.filter_beauty_mode.currentData() == "range"
        w.filter_beauty_min.setEnabled(enabled)
        w.filter_beauty_max.setEnabled(enabled)

    def apply_filters(self, *args):
        self.update_summary()
        all_clusters = self.window.filter_cluster_scope.currentData() == "all"
        self.window.image_list_widget.setDragEnabled(not all_clusters)
        self.window.image_list_widget.setToolTip(
            "Перетаскивание доступно при выборе текущего кластера." if all_clusters else ""
        )
        if self.window.active_cluster_id is not None:
            self.window._render_gallery(self.window.active_cluster_id, preserve_state=True)

    def reset(self):
        w = self.window
        widgets = (w.filter_cluster_scope, w.filter_photo_type, w.filter_face_scope, w.filter_gender,
                   w.filter_eyes, w.filter_mouth, w.filter_beauty_mode,
                   w.filter_count_min, w.filter_count_max,
                   w.filter_beauty_min, w.filter_beauty_max, w.filter_filename,
                   w.btn_filter_selected_photos, w.btn_filter_album_photos)
        previous = [widget.blockSignals(True) for widget in widgets]
        try:
            for combo in widgets[:7]:
                combo.setCurrentIndex(0)
            for spin in widgets[7:11]:
                spin.setValue(-1)
            w.filter_filename.clear()
            w.btn_filter_selected_photos.setChecked(False)
            w.btn_filter_album_photos.setChecked(False)
            w._reload_selected_photo_numbers(False)
            w._reload_album_photo_numbers(False)
        finally:
            for widget, blocked in zip(widgets, previous):
                widget.blockSignals(blocked)
        self.apply_filters()

    def has_active_filters(self):
        w = self.window
        return any((
            w.filter_photo_type.currentData() != "any",
            bool(w.filter_filename.text().strip()),
            w.filter_count_min.value() >= 0, w.filter_count_max.value() >= 0,
            w.filter_gender.currentData() != "any", w.filter_eyes.currentData() != "any",
            w.filter_mouth.currentData() != "any", w.filter_beauty_mode.currentData() != "any",
        ))

    def passes(self, record, filename, cluster_id):
        w = self.window
        count = len(record.faces)
        kind = w.filter_photo_type.currentData()
        if kind == "portrait" and count != 1:
            return False
        if kind == "group" and count <= 1:
            return False
        lower, upper = w.filter_count_min.value(), w.filter_count_max.value()
        if (lower >= 0 and count < lower) or (upper >= 0 and count > upper):
            return False
        if w.filter_filename.text().strip().casefold() not in filename.casefold():
            return False
        gender, eyes = w.filter_gender.currentData(), w.filter_eyes.currentData()
        mouth, beauty = w.filter_mouth.currentData(), w.filter_beauty_mode.currentData()
        if (gender, eyes, mouth, beauty) == ("any", "any", "any", "any"):
            return True
        faces = record.faces
        scope = w.filter_face_scope.currentData()
        if scope == "cluster":
            if not str(cluster_id).isdigit():
                return False
            if w.mode == "matches":
                faces = [face for face in faces if str(face.extra_data.get("matched_portrait_cluster_label")) == str(cluster_id)]
            else:
                faces = [face for face in faces if str(face.cluster_label) == str(cluster_id)]
        if not faces:
            return False
        predicate = lambda face: _face_matches(
            face, gender, eyes, mouth, beauty,
            w.filter_beauty_min.value(), w.filter_beauty_max.value(),
        )
        return all(map(predicate, faces)) if scope == "all" else any(map(predicate, faces))
