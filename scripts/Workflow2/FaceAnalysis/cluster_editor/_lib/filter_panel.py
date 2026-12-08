"""Элементы вкладки фильтров галереи."""

from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox,
    QToolButton, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from .dialog_theme import style_primary_button


def _combo(options):
    widget = QComboBox()
    for text, value in options:
        widget.addItem(text, value)
    return widget


def _range_spin(maximum):
    spin = QSpinBox()
    spin.setRange(-1, maximum)
    spin.setSpecialValueText("Любое")
    spin.setValue(-1)
    spin.setMaximumWidth(96)
    return spin


def _add_section(layout, group):
    """Добавить независимый сворачиваемый раздел условий."""
    section = QWidget()
    section_layout = QVBoxLayout(section)
    section_layout.setContentsMargins(0, 0, 0, 0)
    button = QToolButton()
    button.setText(group.title())
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setArrowType(Qt.ArrowType.DownArrow)
    button.setCheckable(True)
    button.setChecked(True)
    group.setTitle("")
    button.toggled.connect(group.setVisible)
    button.toggled.connect(lambda checked: button.setArrowType(
        Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
    ))
    section_layout.addWidget(button)
    section_layout.addWidget(group)
    layout.addWidget(section)


def build_filter_panel(window):
    """Создать компактные группы условий и настройки поиска похожих лиц."""
    panel = QWidget()
    outer = QVBoxLayout(panel)
    outer.setContentsMargins(6, 6, 6, 6)
    window.filter_result_label = QLabel("Результат: —")
    outer.addWidget(window.filter_result_label)
    window.btn_reset_filters = QPushButton("Сбросить все фильтры")
    style_primary_button(window.btn_reset_filters)
    outer.addWidget(window.btn_reset_filters, alignment=Qt.AlignmentFlag.AlignLeft)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    content = QWidget()
    layout = QVBoxLayout(content)

    selection = QGroupBox("Выбор фотографий")
    selection_layout = QVBoxLayout(selection)
    window.btn_filter_selected_photos = QPushButton("Выбраны пользователями")
    window.btn_filter_selected_photos.setCheckable(True)
    window.btn_filter_selected_photos.setToolTip("Только фотографии, выбранные пользователями")
    window.btn_filter_selected_photos.toggled.connect(window._on_selected_photos_toggled)
    window.btn_filter_album_photos = QPushButton("Выбраны для альбома")
    window.btn_filter_album_photos.setCheckable(True)
    window.btn_filter_album_photos.setToolTip("Только фотографии, выбранные для альбома")
    window.btn_filter_album_photos.toggled.connect(window._on_album_photos_toggled)
    selection_layout.addWidget(window.btn_filter_selected_photos)
    selection_layout.addWidget(window.btn_filter_album_photos)
    window.filter_source_status = QLabel("Все фотографии")
    window.filter_source_status.setWordWrap(True)
    selection_layout.addWidget(window.filter_source_status)
    _add_section(layout, selection)

    photos = QGroupBox("Фотография")
    form = QFormLayout(photos)
    window.filter_cluster_scope = _combo([
        ("Текущий кластер", "current"), ("Все кластеры", "all")
    ])
    window.filter_cluster_scope.setToolTip(
        "В режиме всех кластеров фотографии объединяются без повторов; перетаскивание отключено."
    )
    window.filter_photo_type = _combo([("Любой", "any"), ("Портрет", "portrait"), ("Групповое фото", "group")])
    window.filter_filename = QLineEdit()
    window.filter_filename.setPlaceholderText("Имя или номер фотографии")
    window.filter_count_min = _range_spin(9999)
    window.filter_count_max = _range_spin(9999)
    count_row = QHBoxLayout()
    count_row.addWidget(window.filter_count_min)
    count_row.addWidget(QLabel("—"))
    count_row.addWidget(window.filter_count_max)
    count_row.addStretch()
    form.addRow("Искать в:", window.filter_cluster_scope)
    form.addRow("Тип:", window.filter_photo_type)
    form.addRow("Имя / номер:", window.filter_filename)
    form.addRow("Лиц от / до:", count_row)
    _add_section(layout, photos)

    faces = QGroupBox("Лица")
    form = QFormLayout(faces)
    scopes = [("Любое лицо", "any"), ("Все лица", "all")]
    if window.mode in {"face", "matches"}:
        scopes.append(("Лицо текущего кластера", "cluster"))
    scopes.append(("Неопознанные лица", "unrecognized"))
    window.filter_face_scope = _combo(scopes)
    window.filter_gender = _combo([("Любой", "any"), ("Мужской", "male"), ("Женский", "female"), ("Нет данных", "unknown")])
    window.filter_eyes = _combo([("Любое", "any"), ("Оба открыты", "open"), ("Есть закрытый", "closed"), ("Нет данных", "unknown")])
    window.filter_mouth = _combo([("Любое", "any"), ("Открыт", "open"), ("Закрыт", "closed"), ("Нет данных", "unknown")])
    window.filter_beauty_mode = _combo([("Любая", "any"), ("Диапазон", "range"), ("Нет данных", "unknown")])
    window.filter_beauty_min = _range_spin(100)
    window.filter_beauty_max = _range_spin(100)
    beauty_row = QHBoxLayout()
    beauty_row.addWidget(window.filter_beauty_min)
    beauty_row.addWidget(QLabel("—"))
    beauty_row.addWidget(window.filter_beauty_max)
    beauty_row.addStretch()
    form.addRow("Проверять:", window.filter_face_scope)
    form.addRow("Пол:", window.filter_gender)
    form.addRow("Глаза:", window.filter_eyes)
    form.addRow("Рот:", window.filter_mouth)
    form.addRow("AI-оценка:", window.filter_beauty_mode)
    form.addRow("Оценка от / до:", beauty_row)
    _add_section(layout, faces)
    window.filter_scope_status = QLabel()
    window.filter_scope_status.setWordWrap(True)
    layout.addWidget(window.filter_scope_status)

    if window.mode == "matches":
        from .similar_faces_controller import DEFAULT_SIMILARITY_DISTANCE
        search = QGroupBox("Поиск похожих лиц")
        form = QFormLayout(search)
        window.spin_similarity_distance = QDoubleSpinBox()
        window.spin_similarity_distance.setRange(0.0, 2.0)
        window.spin_similarity_distance.setDecimals(2)
        window.spin_similarity_distance.setSingleStep(0.01)
        window.spin_similarity_distance.setValue(DEFAULT_SIMILARITY_DISTANCE)
        window.spin_similarity_distance.setToolTip("Максимальное косинусное расстояние поиска; меньше — строже. Это не фильтр галереи.")
        form.addRow("Порог сходства:", window.spin_similarity_distance)
        _add_section(layout, search)
    layout.addStretch()
    scroll.setWidget(content)
    outer.addWidget(scroll)
    return panel
