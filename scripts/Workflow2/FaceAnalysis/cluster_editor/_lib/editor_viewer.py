"""
Модуль, содержащий виджет для просмотра изображений (ImageViewer).
Реализует навигацию по локации, переходы по кластеру «Неопознанные» и подсветку лиц.
"""
from bisect import bisect_left
import logging
import re
from typing import List, Optional

from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QGraphicsView,
    QGraphicsScene, QGraphicsPixmapItem, QPushButton, 
    QGraphicsRectItem, QGraphicsTextItem, QMenu
)
from PySide6.QtGui import (
    QPixmap, QWheelEvent, QAction, QKeySequence, QPainter, QTransform,
    QPen, QColor, QBrush, QShortcut
)
from PySide6.QtCore import Qt, QTimer, QEvent, QKeyCombination, Slot

from pysm_lib.pysm_theme_api import set_widget_class, theme_api
from pysm_lib.pysm_image_cache import (
    AsyncImageLoader,
    AsyncImageResult,
    ImageRequest,
    QtImageCache,
)

from .dialog_window_state import bind_dialog_state
from .strategies.base import natural_sort_key

logger = logging.getLogger(__name__)

def _matches_assignment_window(viewer):
    """Возвращает редактор только для просмотрщика с разрешённым назначением."""
    window = viewer.parent()
    if (viewer.allow_face_assignment and getattr(window, 'mode', None) == 'matches'
            and getattr(window, 'data_manager', None) is viewer.data_manager
            and hasattr(window, 'menu_manager')):
        return window
    return None


def natural_keys(text):
    """Сортировка строк с числами в человеческом порядке."""
    return[int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', text)]


def _label_style(entries):
    """Choose one label width and font size for all recognized faces on a photo."""
    if not entries:
        return None
    max_width = min(width for _, width in entries)
    probe = QGraphicsTextItem()
    probe.document().setDocumentMargin(0)
    font = probe.font()
    font.setBold(True)
    labels = {text for text, _ in entries} | {"88"}
    for size in range(28, 0, -1):
        font.setPointSize(size)
        probe.setFont(font)
        widths = []
        for label in labels:
            probe.setPlainText(label)
            widths.append(probe.boundingRect().width())
        width = max(widths)
        padding = max(1.0, width * 0.12)
        background_width = width + 2 * padding
        if background_width <= max_width or size == 1:
            scale = min(1.0, max_width / background_width)
            return size, scale, background_width * scale


class ImageViewer(QDialog):
    """
    Модальное окно для просмотра изображений.
    Умеет отрисовывать цветные рамки лиц и осуществляет навигацию по локациям.
    """

    def __init__(
        self,
        data_manager,
        start_filename: str,
        parent=None,
        target_face_index: Optional[int] = None,
        draw_boxes: bool = True,
        *,
        allow_face_assignment: bool = True,
        navigate_unrecognized: bool = False,
        image_cache: QtImageCache,
        image_loader: AsyncImageLoader,
    ):
        super().__init__(parent)
        self.prev_unrecognized_button = None
        self.next_unrecognized_button = None
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint | Qt.WindowType.WindowMinimizeButtonHint)
        
        self.data_manager = data_manager
        self.allow_face_assignment = allow_face_assignment
        self.target_face_index = target_face_index
        self.draw_boxes = draw_boxes # Флаг отрисовки рамок
        self.image_cache = image_cache
        self.image_loader = image_loader
        self._image_channel = ("image-viewer", id(self))
        
        self.is_fitted_in_view = False
        self.filenames = list()
        self.current_index = 0

        self.setWindowTitle("Просмотр изображений (Контекст локации)")
        self.setMinimumSize(900, 700)

        self._build_navigation_list(start_filename)
        self._init_ui(navigate_unrecognized)
        bind_dialog_state(self, "image_viewer")
        self.image_loader.imageReady.connect(self._on_image_ready)
        self._load_image()

    def _build_navigation_list(self, start_filename: str):
        """Формирует список файлов для навигации Вперед/Назад на основе текущей локации."""
        record = self.data_manager.records.get(start_filename)
        location_cluster = record.location_cluster if record else None

        files_in_context = list()
        if location_cluster is not None:
            # Собираем все фото из этой же локации
            for f_name, r in self.data_manager.records.items():
                if r.location_cluster == location_cluster:
                    files_in_context.append(f_name)
        else:
            # Если локации нет, листаем по всем фото
            files_in_context = list(self.data_manager.records.keys())

        # Сортируем естественно (как в проводнике)
        self.filenames = sorted(files_in_context, key=natural_keys)

        try:
            self.current_index = self.filenames.index(start_filename)
        except ValueError:
            self.filenames.insert(0, start_filename)
            self.current_index = 0

    def _init_ui(self, navigate_unrecognized: bool):
        main_layout = QVBoxLayout(self)

        # Сцена и View
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.view.installEventFilter(self)
        self.view.viewport().installEventFilter(self)

        # Нижняя панель
        self.nav_label = QLabel()
        self.filename_label = QLabel()
        self.filename_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        self.prev_button = QPushButton("<< Предыдущее")
        self.next_button = QPushButton("Следующее >>")

        self.prev_button.clicked.connect(self.show_previous_image)
        self.next_button.clicked.connect(self.show_next_image)

        bottom_layout = QHBoxLayout()
        bottom_layout.addWidget(self.nav_label)
        bottom_layout.addStretch()
        if navigate_unrecognized:
            self.prev_unrecognized_button = self._create_unrecognized_button("<", forward=False)
            self.next_unrecognized_button = self._create_unrecognized_button(">", forward=True)
            bottom_layout.addWidget(self.prev_unrecognized_button)
        bottom_layout.addWidget(self.prev_button)
        bottom_layout.addWidget(self.next_button)
        if self.next_unrecognized_button is not None:
            bottom_layout.addWidget(self.next_unrecognized_button)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.filename_label)

        main_layout.addWidget(self.view, 1)
        main_layout.addLayout(bottom_layout)

        # Шорткаты
        prev_action = QAction(self); prev_action.setShortcut(QKeySequence(Qt.Key.Key_Left)); prev_action.triggered.connect(self.show_previous_image)
        next_action = QAction(self); next_action.setShortcut(QKeySequence(Qt.Key.Key_Right)); next_action.triggered.connect(self.show_next_image)
        close_action = QAction(self); close_action.setShortcut(QKeySequence(Qt.Key.Key_Escape)); close_action.triggered.connect(self.reject)
        self.addActions([prev_action, next_action, close_action])
        if _matches_assignment_window(self) is not None:
            assign_shortcut = QShortcut(self)
            assign_shortcut.setKeys([
                QKeySequence(Qt.Key.Key_1),
                QKeySequence(QKeyCombination(Qt.KeyboardModifier.KeypadModifier, Qt.Key.Key_1)),
            ])
            assign_shortcut.setAutoRepeat(False)
            assign_shortcut.activated.connect(self._assign_face_with_shortcut)

    def _create_unrecognized_button(self, text: str, *, forward: bool) -> QPushButton:
        """Создаёт навигационную кнопку с акцентом danger из активной темы."""
        button = QPushButton(text)
        direction = "Следующее" if forward else "Предыдущее"
        description = f"{direction} фото в кластере «Неопознанные»"
        button.setToolTip(description)
        button.setAccessibleName(description)
        button.clicked.connect(lambda: self._show_unrecognized_image(forward=forward))
        set_widget_class(button, "danger")
        # Используем цвета текущей темы и там, где класс danger не определён.
        rules = [("disabled", "status_skipped")]
        stylesheet = QApplication.instance().styleSheet()
        if 'class~="danger"' not in stylesheet and "class~='danger'" not in stylesheet:
            rules.append(("enabled", "status_error"))
        qss = []
        for state, theme_key in rules:
            style = theme_api.get_parsed_style(theme_key)
            colors = {key: style[key] for key in ("background-color", "color") if key in style}
            if state == "disabled" and "background-color" in colors:
                colors["border-color"] = colors["background-color"]
            if colors:
                declarations = "; ".join(f"{key}: {value}" for key, value in colors.items())
                qss.append(f"QPushButton:{state} {{ {declarations}; }}")
        if qss:
            button.setStyleSheet(" ".join(qss))
        return button

    def _unrecognized_neighbors(self) -> tuple[Optional[str], Optional[str]]:
        """Берёт актуальный список служебного кластера, не учитывая фильтры галереи."""
        current_fname = self.filenames[self.current_index]
        # Стратегия matches уже отсортировала кластер по натуральному ключу.
        files = self.data_manager.get_files_for_cluster({}, "error_matches")
        try:
            position = files.index(current_fname)
        except ValueError:
            # Если текущее фото не в кластере, ищем соседей по его имени.
            position = next_position = bisect_left(
                files, natural_sort_key(current_fname), key=natural_sort_key,
            )
        else:
            next_position = position + 1
        previous = files[position - 1] if position > 0 else None
        following = files[next_position] if next_position < len(files) else None
        return previous, following

    def _update_unrecognized_buttons(self) -> None:
        if self.prev_unrecognized_button is not None:
            previous, following = self._unrecognized_neighbors()
            self.prev_unrecognized_button.setEnabled(previous is not None)
            self.next_unrecognized_button.setEnabled(following is not None)

    def _show_unrecognized_image(self, *, forward: bool) -> None:
        """Переходит к соседнему снимку из кластера и восстанавливает контекст его локации."""
        previous, following = self._unrecognized_neighbors()
        filename = following if forward else previous
        if filename is None:
            self._update_unrecognized_buttons()
            return
        # После перехода в другую локацию обычные кнопки листают снимки новой локации.
        self._build_navigation_list(filename)
        self.target_face_index = None
        self._load_image()
        self.fit_in_view()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            # Назначения из вложенных диалогов могут изменить состав кластера.
            self._update_unrecognized_buttons()

    def eventFilter(self, source, event):
        if source is self.view.viewport() and event.type() == QEvent.Type.ContextMenu:
            if self._show_face_context_menu(event):
                return True
        if source in (self.view, self.view.viewport()) and event.type() == QEvent.Type.Wheel:
            self._zoom_with_wheel(event)
            return True
        if source is self.view and event.type() == QEvent.Type.MouseButtonDblClick:
            if self.is_fitted_in_view:
                self._zoom_to_100_percent()
            else:
                self.fit_in_view()
            return True 
        return super().eventFilter(source, event)

    def _face_index_at(self, point):
        """Находит видимую рамку в координатах сцены, включая её внутренность."""
        if not self.draw_boxes or not self.filenames:
            return None
        record = self.data_manager.records.get(self.filenames[self.current_index])
        if not record:
            return None
        hits = []
        for index, face in enumerate(record.faces):
            if self.target_face_index is not None and index != self.target_face_index:
                continue
            if len(face.bbox) != 4:
                continue
            x1, x2 = sorted((face.bbox[0], face.bbox[2]))
            y1, y2 = sorted((face.bbox[1], face.bbox[3]))
            if x1 <= point.x() <= x2 and y1 <= point.y() <= y2:
                hits.append(((x2 - x1) * (y2 - y1), index))
        return min(hits)[1] if hits else None

    def _assign_face_with_shortcut(self):
        """Открывает выбор кластера для первого неопознанного лица на снимке."""
        window = _matches_assignment_window(self)
        if window is None or not self.filenames:
            return
        filename = self.filenames[self.current_index]
        record = self.data_manager.records.get(filename)
        if record is None or record.image_type != 'group':
            return
        for index, face in enumerate(record.faces):
            if not face.is_trash and face.extra_data.get('matched_portrait_cluster_label') is None:
                window.menu_manager.assign_face_to_cluster(filename, index, face, parent=self)
                return

    def _show_face_context_menu(self, event):
        window = _matches_assignment_window(self)
        if window is None:
            return False
        index = self._face_index_at(self.view.mapToScene(event.pos()))
        if index is None:
            return False
        filename = self.filenames[self.current_index]
        record = self.data_manager.records.get(filename)
        face = record.faces[index]
        if record.image_type != 'group' or face.is_trash:
            return False
        menu = QMenu(self)
        if face.extra_data.get('matched_portrait_cluster_label') is None:
            menu.addAction("Идентифицировать лицо…").triggered.connect(
                lambda: window.menu_manager.assign_face_to_cluster(filename, index, face, parent=self)
            )
        else:
            menu.addAction("Отменить идентификацию лица").triggered.connect(
                lambda: window.menu_manager.unassign_face_from_cluster(filename, index, face, parent=self)
            )
        menu.exec(event.globalPos())
        menu.deleteLater()
        return True

    def _draw_bounding_box(
        self, bbox: List[float], is_recognized: bool,
        text: Optional[str] = None, tooltip: str = "", label_style=None,
    ):
        """Отрисовывает рамку на сцене поверх изображения с поддержкой хинта (tooltip)."""
        if not bbox or len(bbox) != 4:
            return

        x1, y1, x2, y2 = map(int, bbox)
        if x1 > x2: x1, x2 = x2, x1
        if y1 > y2: y1, y2 = y2, y1
        w = x2 - x1
        h = y2 - y1

        color = QColor(0, 255, 0) if is_recognized else QColor(255, 0, 0)
        
        rect_item = QGraphicsRectItem(x1, y1, w, h)
        pen = QPen(color)
        pen.setWidth(4)
        rect_item.setPen(pen)
        
        # Добавляем всплывающий хинт к рамке
        if tooltip:
            rect_item.setToolTip(tooltip)
            
        self.scene.addItem(rect_item)

        if text and w > 0:
            text_item = QGraphicsTextItem(text)
            # Black remains legible on both the bright green and red frame colors.
            text_item.setDefaultTextColor(Qt.GlobalColor.black)
            text_item.document().setDocumentMargin(0)
            
            font = text_item.font()
            font.setBold(True)
            size, scale, label_width = label_style or _label_style([(text, w)])
            font.setPointSize(size)
            text_item.setFont(font)
            text_rect = text_item.boundingRect()
            text_item.setScale(scale)
            
            text_bg = QGraphicsRectItem(0, 0, label_width, text_rect.height() * scale)
            text_bg.setBrush(QBrush(color))
            text_bg.setPen(Qt.PenStyle.NoPen)
            
            text_height = text_rect.height() * scale
            pos_y = y1 - text_height if y1 >= text_height else y1
            left_edge = rect_item.sceneBoundingRect().left()
            text_item.setPos(left_edge + (label_width - text_rect.width() * scale) / 2, pos_y)
            text_bg.setPos(left_edge, pos_y)
            
            # Добавляем хинт к тексту и фону текста, чтобы он работал по всей площади
            if tooltip:
                text_item.setToolTip(tooltip)
                text_bg.setToolTip(tooltip)
            
            self.scene.addItem(text_bg)
            self.scene.addItem(text_item)

    def _load_image(self):
        """Загружает текущее изображение и рисует рамки (если включено)."""
        current_fname = self.filenames[self.current_index]
        
        if hasattr(self.parent(), '_get_image_path'):
            path = self.parent()._get_image_path(current_fname)
        else:
            path = self.data_manager.working_dir / "JPG" / current_fname
        
        self.image_loader.cancel(self._image_channel)
        self.scene.clear()
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.nav_label.setText(f"Фото {self.current_index + 1} из {len(self.filenames)}")
        self.filename_label.setText(current_fname)
        self.prev_button.setEnabled(self.current_index > 0)
        self.next_button.setEnabled(self.current_index < len(self.filenames) - 1)
        self._update_unrecognized_buttons()

        source_size = self.image_cache.source_size(path)
        if source_size[0] <= 0 or source_size[1] <= 0:
            logger.warning(f"Не удалось прочитать размер изображения: {path}")
            return
        request = ImageRequest(
            path,
            source_size,
            mode="fit",
            variant="cluster_editor.viewer.v2",
        )
        self.image_loader.request(
            request,
            channel=self._image_channel,
            persist=False,
        )

    @Slot(object)
    def _on_image_ready(self, result: AsyncImageResult) -> None:
        if result.channel != self._image_channel:
            return
        if result.image.isNull():
            logger.warning("Не удалось загрузить изображение для просмотра")
            return

        self.pixmap_item.setPixmap(QPixmap.fromImage(result.image))
        self._draw_face_overlays()
        self.scene.setSceneRect(self.pixmap_item.boundingRect())
        QTimer.singleShot(0, self.fit_in_view)

    def refresh_face_assignments(self):
        """Обновляет рамки и переходы без повторной загрузки и сброса зума."""
        self.target_face_index = None
        for item in self.scene.items():
            if item is not self.pixmap_item:
                self.scene.removeItem(item)
        self._draw_face_overlays()
        self._update_unrecognized_buttons()

    def _draw_face_overlays(self):
        """Рисует рамки по актуальным назначениям лиц текущего снимка."""
        if not self.draw_boxes or not self.filenames:
            return
        record = self.data_manager.records.get(self.filenames[self.current_index])
        if not record:
            return
        matches_group = getattr(self.parent(), 'mode', None) == 'matches' and record.image_type == 'group'
        face_labels = []
        label_entries = []
        for face in record.faces:
            rec_id = face.extra_data.get('matched_portrait_cluster_label')
            if rec_id is None and not matches_group:
                rec_id = face.cluster_label
            label = str(rec_id) if rec_id is not None and str(rec_id) not in ("-1", "trash", "None") else None
            face_labels.append(label)
            if label is not None and len(face.bbox) == 4:
                width = abs(int(face.bbox[2]) - int(face.bbox[0]))
                if width:
                    label_entries.append((label, width))

        label_style = _label_style(label_entries) if self.target_face_index is None else None
        for index, (face, label) in enumerate(zip(record.faces, face_labels)):
            if self.target_face_index is not None and index != self.target_face_index:
                continue
            tooltip = self.data_manager.student_label(face.student_id) or face.temp_child_name or ""
            self._draw_bounding_box(
                face.bbox,
                is_recognized=label is not None or self.target_face_index is not None,
                text=label if self.target_face_index is None else None,
                tooltip=tooltip,
                label_style=label_style,
            )

    def done(self, result: int) -> None:
        self.image_loader.cancel(self._image_channel)
        try:
            self.image_loader.imageReady.disconnect(self._on_image_ready)
        except (RuntimeError, TypeError):
            pass
        super().done(result)

    def fit_in_view(self):
        self.view.fitInView(self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self.is_fitted_in_view = True

    def _zoom_to_100_percent(self):
        self.view.setTransform(QTransform())
        self.is_fitted_in_view = False

    def wheelEvent(self, event: QWheelEvent):
        self._zoom_with_wheel(event)

    def _zoom_with_wheel(self, event: QWheelEvent):
        """Consume wheel input and scale around the photograph's center."""

        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta or self.pixmap_item.pixmap().isNull():
            event.accept()
            return
        self.is_fitted_in_view = False
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.view.scale(factor, factor)
        self.view.centerOn(self.pixmap_item.sceneBoundingRect().center())
        event.accept()

    def show_previous_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.target_face_index = None 
            self._load_image()
            self.fit_in_view()

    def show_next_image(self):
        if self.current_index < len(self.filenames) - 1:
            self.current_index += 1
            self.target_face_index = None 
            self._load_image()
            self.fit_in_view()
