"""Параметри методу та шляхи до моделей."""
import os
from dataclasses import dataclass, field
from pathlib import Path

# Кореневий каталог проєкту (можна перевизначити змінною середовища ROIPRIO_ROOT)
ROOT = Path(os.environ.get("ROIPRIO_ROOT", Path(__file__).resolve().parent.parent))
MODELS_DIR = ROOT / "models"
ART_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
SEGMENTER_MODEL = MODELS_DIR / "selfie_multiclass.tflite"
POSE_MODEL = MODELS_DIR / "pose_landmarker_full.task"

# Класи моделі SelfieMulticlass 256x256
SEG_BACKGROUND, SEG_HAIR, SEG_BODY_SKIN, SEG_FACE_SKIN, SEG_CLOTHES, SEG_OTHERS = range(6)

# Анатомічні ділянки (індекс -> назва)
REGIONS = [
    "голова", "шия", "грудна клітка", "живіт і таз",
    "ліве плече", "ліве передпліччя з кистю",
    "праве плече", "праве передпліччя з кистю",
    "ліве стегно", "ліва гомілка зі стопою",
    "праве стегно", "права гомілка зі стопою",
]

# Клінічна вага ділянки (апріорний пріоритет за логікою MARCH):
# голова, шия, тулуб і стегна (зони масивної кровотечі) мають вищу вагу
ANATOMICAL_WEIGHT = [1.00, 1.00, 0.95, 0.90, 0.75, 0.60, 0.75, 0.60, 0.85, 0.60, 0.85, 0.60]


@dataclass
class MethodParams:
    """Параметри етапу пріоритизації."""
    work_height: int = 600          # висота робочої копії для селекції, пікс.
    cell_rel: float = 1 / 22        # розмір комірки відносно висоти постаті
    cell_min: int = 14              # мінімальний розмір комірки, пікс.
    min_person_frac: float = 0.25   # мінімальна частка постаті в комірці
    lam: float = 0.75               # частка інформативності в пріоритеті
    tau: float = 0.50               # поріг імовірності для адаптивного відбору
    budget_min: float = 0.04        # мінімальна частка площі постаті
    budget_max: float = 0.40        # максимальна частка площі постаті
    context_cells: int = 1          # радіус морфологічного злиття комірок
    min_fill: float = 0.45          # мінімальне заповнення габариту компоненти
    tile_cells: int = 4             # розмір макроблоку для розбиття, комірок
    roi_pad: int = 12               # контекстне поле ROI в повній роздільності, пікс.


@dataclass
class AnalyzerParams:
    """Параметри модуля детального аналізу."""
    stride: int = 4                 # крок щільної класифікації, пікс.
    threshold: float = 0.5          # поріг імовірності ураження
    min_area: int = 120             # мінімальна площа компоненти, пікс.
    scales: tuple = field(default_factory=lambda: (5, 11, 23))
