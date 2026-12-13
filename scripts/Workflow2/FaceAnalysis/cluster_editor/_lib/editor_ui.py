# -*- coding: utf-8 -*-

"""
Модуль для построения графического интерфейса (UI Builder) главного окна редактора.
Отделяет логику визуального представления от бизнес-логики.
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSplitter,
    QLineEdit, QMenu, QListWidget, QSlider, QTextEdit, QProgressBar, QTabWidget, QSizePolicy,
)
from PySide6.QtCore import Qt

from .editor_widgets import ImageDragListWidget, ClusterDropListWidget, FaceDetailsWidget
from .editor_delegates import FACE_MIN, FACE_MAX, FACE_SIZE, FACE_SIZE_PORTRAIT
from .dialog_theme import emphasize, information_block, style_primary_button
from .filter_panel import build_filter_panel

# --- Интеграция с контекстом системы ---
try:
    from pysm_lib import pysm_context
    from pysm_lib.pysm_theme_api import set_widget_class
    from pysm_lib.pysm_icons import icons as pysm_icons    
    try:
        from pysm_lib.window_state_manager import WindowStateManager
    except ImportError:
        try:
            from pysm_lib.win_state_claster_editor import WindowStateManager
        except ImportError:
            WindowStateManager = None
    IS_MANAGED_RUN = True
except ImportError:
    IS_MANAGED_RUN = False
    pysm_context = None
    pysm_icons = None
    WindowStateManager = None
    def set_widget_class(widget, css_class):
        pass


def _add_section_header(layout: QVBoxLayout, name: str, text: str, *, hint: str = "") -> QLabel:
    """Добавляет заголовок в стиле окна выбора кластера с необязательной подсказкой."""
    header = information_block(layout.parentWidget(), name, "collection_info")
    header.setSizePolicy(QSizePolicy.Policy.Preferred,
                         QSizePolicy.Policy.Preferred if hint else QSizePolicy.Policy.Fixed)
    content = QVBoxLayout(header) if hint else QHBoxLayout(header)
    content.setContentsMargins(12, 8, 12, 8)
    label = QLabel(text, header)
    # Длинное название кластера не должно фиксировать минимальную ширину панели.
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    emphasize(label, 2)
    content.addWidget(label)
    if hint:
        content.setSpacing(3)
        hint_label = QLabel(hint, header)
        hint_label.setObjectName(f"{name}Hint")
        hint_label.setWordWrap(True)
        content.addWidget(hint_label)
    layout.addWidget(header)
    return label


class EditorUIBuilder:
    """Класс-строитель, отвечающий за инициализацию всех виджетов главного окна."""

    @staticmethod
    def build_ui(window):
        """Создает и размещает все виджеты на переданном экземпляре QMainWindow."""
        window.setGeometry(0, 0, 1460, 900)
        
        central_widget = QWidget()
        window.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        window.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(window.main_splitter, 1)        

        # =====================================================================
        # 1. LEFT PANEL (Список кластеров)
        # =====================================================================
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        left_label_text = "Список кластеров"
        if window.mode == 'matches': left_label_text = "Эталоны (Портреты)"
        elif window.mode == 'cleaning': left_label_text = "Технические группы"
        
        window.cluster_list_title = _add_section_header(
            left_layout, "clusterListHeader", f"{window.photo_session}: {left_label_text}"
        )
        
        window.search_bar = QLineEdit()
        window.search_bar.setPlaceholderText("Поиск...")
        window.search_bar.textChanged.connect(window._on_search_text_changed)
        left_layout.addWidget(window.search_bar)

        window.cluster_list_widget = ClusterDropListWidget(window)
        window.cluster_list_widget.setItemDelegate(window.cluster_delegate)
        window.cluster_list_widget.setViewMode(QListWidget.ViewMode.IconMode)
        window.cluster_list_widget.setResizeMode(QListWidget.ResizeMode.Adjust)
        window.cluster_list_widget.setSpacing(10)
        
        window.cluster_list_widget.itemDoubleClicked.connect(window.menu_manager.rename_cluster_action)
                
        window.cluster_list_widget.currentItemChanged.connect(window._on_cluster_selected)
        window.cluster_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        
        window.cluster_list_widget.customContextMenuRequested.connect(window.menu_manager.show_cluster_context_menu)
        
        window.cluster_list_widget.setAcceptDrops(True)
        window.cluster_list_widget.setDragDropMode(QListWidget.DragDropMode.DropOnly) 
        window.cluster_list_widget.itemsDropped.connect(window._handle_drop)

        left_layout.addWidget(window.cluster_list_widget, 1)

        btn_layout = QHBoxLayout()
        if window.mode != 'cleaning':
            window.export_button = QPushButton("Экспорт")
            export_menu = QMenu(window)
            export_menu.addAction("Все кластеры").triggered.connect(window._on_export_all_triggered)
            export_menu.addAction("Активный кластер").triggered.connect(window._on_export_active_triggered)
            window.export_button.setMenu(export_menu)
            btn_layout.addWidget(window.export_button)

        window.save_button = QPushButton("Сохранить")
        if window.mode == 'cleaning':
            window.save_button.setText("Удалить мусор и Сохранить")
            window.save_button.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")
        else:
            style_primary_button(window.save_button)
        window.save_button.clicked.connect(lambda: window._save_changes(silent=False))
        btn_layout.addWidget(window.save_button)
        
        left_layout.addLayout(btn_layout)

        # =====================================================================
        # 2. CENTER PANEL (Галерея и Фильтры)
        # =====================================================================
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        
        window.gallery_label = _add_section_header(center_layout, "galleryHeader", "Галерея")
        
        window.image_list_widget = ImageDragListWidget(window)
        window.image_list_widget.setViewMode(QListWidget.ViewMode.IconMode)
        window.image_list_widget.setResizeMode(QListWidget.ResizeMode.Adjust)
        window.image_list_widget.setSpacing(10)
        window.image_list_widget.setItemDelegate(window.image_delegate)
        window.image_list_widget.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        window.image_list_widget.setDragEnabled(True)
        window.image_list_widget.setDragDropMode(QListWidget.DragDropMode.DragOnly)
        window.image_list_widget.itemDoubleClicked.connect(window._open_image_viewer)
        window.image_list_widget.currentItemChanged.connect(window._update_face_panel)
        
        window.image_list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        
        window.image_list_widget.customContextMenuRequested.connect(window.menu_manager.show_gallery_context_menu)
        
        center_layout.addWidget(window.image_list_widget, 1)

        filter_widget = build_filter_panel(window)

        # =====================================================================
        # 3. RIGHT PANEL (Детали лица)
        # =====================================================================
        window.main_splitter.addWidget(left_widget)
        window.main_splitter.addWidget(center_widget)
        window.filter_tabs = QTabWidget()
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(6, 6, 6, 6)
        
        if window.data_manager.strategy.show_face_details_panel():
            
            window.photo_info_label = _add_section_header(right_layout, "photoInfoHeader", "Информация о фото")
            
            window.photo_info_viewer = QTextEdit()
            window.photo_info_viewer.setReadOnly(True)
            right_layout.addWidget(window.photo_info_viewer, 15) 
            
            faces_hint = (
                "Для работы с неопознанными лицами используйте контекстное меню "
                "или нажмите на клавиатуре клавишу 1"
                if window.mode == "matches" else ""
            )
            _add_section_header(right_layout, "photoFacesHeader", "Лица на фото", hint=faces_hint)
            window.face_details_widget = FaceDetailsWidget(window, mode=window.mode)
            if IS_MANAGED_RUN: set_widget_class(window.face_details_widget, "face-panel")
            
            window.face_details_widget.currentItemChanged.connect(window._on_face_item_clicked)
            window.face_details_widget.itemDoubleClicked.connect(window._on_face_item_double_clicked)
            window.face_details_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            
            window.face_details_widget.customContextMenuRequested.connect(window.menu_manager.show_face_details_context_menu)            

            right_layout.addWidget(window.face_details_widget, 51)
            
            window.face_size_slider = QSlider(Qt.Orientation.Horizontal)
            window.face_size_slider.setRange(FACE_MIN, FACE_MAX)
            if window.mode == 'face':
                window.face_size_slider.setValue(FACE_SIZE_PORTRAIT)
            else:
                window.face_size_slider.setValue(FACE_SIZE)
                
            window.face_size_slider.valueChanged.connect(window._on_face_size_changed)
            right_layout.addWidget(window.face_size_slider)
            
            _add_section_header(right_layout, "selectedFaceHeader", "Информация о выбранном лице")
            window.face_info_viewer = QTextEdit()
            window.face_info_viewer.setReadOnly(True)
            right_layout.addWidget(window.face_info_viewer, 24)

        else:
            right_layout.addWidget(QLabel("Информация о лицах недоступна в режиме cleaning."))
        window.filter_tabs.addTab(right_widget, "Информация")
        window.filter_tabs.addTab(filter_widget, "Фильтры")
        window.filter_tabs.setMinimumWidth(240)
        if not window.data_manager.strategy.show_face_details_panel():
            window.filter_tabs.setTabEnabled(0, False)
            window.filter_tabs.setTabToolTip(0, "Информация о лицах недоступна в режиме cleaning.")
            window.filter_tabs.setCurrentIndex(1)
        window.main_splitter.addWidget(window.filter_tabs)
        window.main_splitter.setCollapsible(2, False)
        window.main_splitter.setStretchFactor(0, 30)
        window.main_splitter.setStretchFactor(1, 45)
        window.main_splitter.setStretchFactor(2, 25)

        window.status_bar = QProgressBar()
        window.status_bar.setTextVisible(True)
        main_layout.addWidget(window.status_bar)
        
        
        # --- Загрузка состояния окна и сплиттеров ---
        if IS_MANAGED_RUN and pysm_context and window.win_state_var_name and WindowStateManager:
            mode_var_name = f"{window.win_state_var_name}.{window.mode}"
            saved_state = pysm_context.get_structured(mode_var_name, dict())
            if saved_state:
                WindowStateManager.restore_state(
                    window=window,
                    state_data=saved_state,
                    splitters={'main': window.main_splitter}
                )
