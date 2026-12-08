"""Подключает общие модули FaceAnalysis и при прямом импорте редактора."""

import sys
from pathlib import Path

face_analysis_root = str(Path(__file__).resolve().parents[2])
if face_analysis_root not in sys.path:
    sys.path.insert(0, face_analysis_root)
