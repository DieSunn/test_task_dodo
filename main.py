"""
Система детекции уборки столиков по видео
==========================================
Запуск: python main.py --video video1.mp4

Архитектура:
  - BaseDetector        — абстрактный интерфейс детектора
  - YOLODetector        — детектор на YOLOv8n + ByteTrack
  - MOG2Detector        — fallback на вычитание фона
  - TableStatemachine   — конечный автомат состояний столика
  - VideoProcessor      — основной пайплайн обработки видео
  - DashboardGenerator  — генератор HTML-отчёта с графиками
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# ─────────────────────────────────────────
# Константы
# ─────────────────────────────────────────

# Детекция
YOLO_MODEL_NAME       = "yolov8n.pt"
YOLO_CONF_THRESHOLD   = 0.4
YOLO_PERSON_CLASS     = 0
MOG2_HISTORY          = 500
MOG2_VAR_THRESHOLD    = 50
MOG2_MIN_CONTOUR_AREA = 2000   # px²

# Логика состояний
STABLE_SECONDS        = 0.5    # антидребезг: сколько секунд держать состояние
ROI_OVERLAP_THRESHOLD = 0.25   # мин. доля bbox внутри ROI для засчитывания

# Визуализация
COLOR_EMPTY    = (34, 197, 94)   # зелёный
COLOR_OCCUPIED = (239, 68, 68)   # красный
COLOR_PERSON   = (251, 146, 60)  # оранжевый
FONT           = cv2.FONT_HERSHEY_SIMPLEX

# События
EVENT_EMPTY    = "TABLE_EMPTY"
EVENT_OCCUPIED = "TABLE_OCCUPIED"
EVENT_APPROACH = "PERSON_APPROACH"

# ─────────────────────────────────────────
# Логирование
# ─────────────────────────────────────────

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("table_detector")
    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "[%(levelname)s] %(asctime)s — %(message)s",
        datefmt="%H:%M:%S"
    ))
    logger.addHandler(handler)
    return logger

logger = setup_logging()


# ─────────────────────────────────────────
# Типы данных
# ─────────────────────────────────────────

# (x, y, w, h) — формат ROI OpenCV
ROIRect  = Tuple[int, int, int, int]
# (x1, y1, x2, y2) — формат bounding box
BBox     = Tuple[int, int, int, int]


@dataclass
class Event:
    frame:         int
    timestamp_sec: float
    event:         str
    track_ids:     List[int] = field(default_factory=list)


# ─────────────────────────────────────────
# Детекторы
# ─────────────────────────────────────────

class BaseDetector(ABC):
    """Абстрактный интерфейс детектора людей."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[BBox]:
        """
        Принимает BGR-кадр, возвращает список bounding boxes
        в формате (x1, y1, x2, y2).
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Человекочитаемое название детектора."""
        ...


class YOLODetector(BaseDetector):
    """
    Детектор на базе YOLOv8n с трекингом ByteTrack.
    Трекинг позволяет каждому человеку иметь устойчивый track_id
    между кадрами — это устраняет ложные события при кратком
    перекрытии или мерцании детекции.
    """

    def __init__(
        self,
        conf: float = YOLO_CONF_THRESHOLD,
        model_name: str = YOLO_MODEL_NAME,
    ) -> None:
        from ultralytics import YOLO  # импорт здесь — чтобы не падать при отсутствии
        logger.info("Загрузка %s ...", model_name)
        self._model = YOLO(model_name)
        self._conf  = conf
        self._track_history: dict[int, List[BBox]] = {}

    @property
    def name(self) -> str:
        return f"YOLOv8n + ByteTrack (conf={self._conf})"

    def detect(self, frame: np.ndarray) -> List[BBox]:
        results = self._model.track(
            frame,
            classes=[YOLO_PERSON_CLASS],
            conf=self._conf,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        boxes: List[BBox] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2))
        return boxes

    def detect_with_ids(
        self, frame: np.ndarray
    ) -> List[Tuple[BBox, Optional[int]]]:
        """Возвращает bbox вместе с track_id (или None если трекер не дал id)."""
        results = self._model.track(
            frame,
            classes=[YOLO_PERSON_CLASS],
            conf=self._conf,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False,
        )
        detections: List[Tuple[BBox, Optional[int]]] = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                tid = int(box.id[0]) if box.id is not None else None
                detections.append(((x1, y1, x2, y2), tid))
        return detections


class MOG2Detector(BaseDetector):
    """
    Fallback-детектор на вычитании фона (MOG2).
    Используется если ultralytics не установлен.
    Не поддерживает трекинг — track_id всегда None.
    """

    def __init__(self) -> None:
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_VAR_THRESHOLD,
            detectShadows=True,
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        logger.warning(
            "Используется MOG2-детектор (без трекинга). "
            "Для лучшего качества установите: pip install ultralytics"
        )

    @property
    def name(self) -> str:
        return "MOG2 Background Subtraction (fallback)"

    def detect(self, frame: np.ndarray) -> List[BBox]:
        mask = self._subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.dilate(mask, self._kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes: List[BBox] = []
        for cnt in contours:
            if cv2.contourArea(cnt) > MOG2_MIN_CONTOUR_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                boxes.append((x, y, x + w, y + h))
        return boxes


def build_detector() -> BaseDetector:
    """Фабрика: пробует YOLO, при ошибке возвращает MOG2."""
    try:
        return YOLODetector()
    except Exception as exc:
        logger.warning("YOLO недоступен (%s), используется MOG2.", exc)
        return MOG2Detector()


# ─────────────────────────────────────────
# Утилиты геометрии
# ─────────────────────────────────────────

def overlap_fraction(bbox: BBox, roi: ROIRect) -> float:
    """
    Возвращает долю площади bbox, которая находится внутри ROI.
    Диапазон: [0.0, 1.0].
    """
    x1, y1, x2, y2 = bbox
    rx, ry, rw, rh  = roi
    rx2, ry2 = rx + rw, ry + rh

    ix1 = max(x1, rx)
    iy1 = max(y1, ry)
    ix2 = min(x2, rx2)
    iy2 = min(y2, ry2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    bbox_area  = max((x2 - x1) * (y2 - y1), 1)
    return inter_area / bbox_area


def is_person_in_roi(bbox: BBox, roi: ROIRect) -> bool:
    """True если bbox перекрывает ROI больше чем на ROI_OVERLAP_THRESHOLD."""
    return overlap_fraction(bbox, roi) >= ROI_OVERLAP_THRESHOLD


# ─────────────────────────────────────────
# Конечный автомат состояний столика
# ─────────────────────────────────────────

class TableStateMachine:
    """
    Отслеживает состояние одного столика и генерирует события.

    Состояния: "EMPTY" | "OCCUPIED"
    Антидребезг: переключение происходит только после STABLE_FRAMES
    кадров подряд с новым состоянием.
    """

    def __init__(self, fps: float, stable_seconds: float = STABLE_SECONDS) -> None:
        self._stable_frames  = max(1, int(fps * stable_seconds))
        self._current        = "EMPTY"
        self._candidate      = "EMPTY"
        self._candidate_cnt  = 0

    @property
    def state(self) -> str:
        return self._current

    def update(
        self,
        frame_idx: int,
        timestamp: float,
        person_boxes: List[BBox],
        roi: ROIRect,
    ) -> Optional[Event]:
        """
        Обновляет автомат для одного кадра.
        Возвращает Event если произошла смена состояния, иначе None.
        """
        occupied = any(is_person_in_roi(b, roi) for b in person_boxes)
        new_candidate = "OCCUPIED" if occupied else "EMPTY"

        if new_candidate == self._candidate:
            self._candidate_cnt += 1
        else:
            self._candidate     = new_candidate
            self._candidate_cnt = 1

        # Состояние меняется только когда кандидат «устоялся»
        if self._candidate_cnt >= self._stable_frames and self._candidate != self._current:
            prev = self._current
            self._current = self._candidate

            if self._current == "OCCUPIED":
                event_type = (
                    EVENT_APPROACH if prev == "EMPTY" else EVENT_OCCUPIED
                )
            else:
                event_type = EVENT_EMPTY

            return Event(
                frame=frame_idx,
                timestamp_sec=round(timestamp, 2),
                event=event_type,
            )

        return None


# ─────────────────────────────────────────
# Визуализация
# ─────────────────────────────────────────

def draw_roi_box(frame: np.ndarray, roi: ROIRect, state: str) -> None:
    """Рисует прямоугольник ROI с цветом по состоянию."""
    x, y, w, h = roi
    color = COLOR_EMPTY if state == "EMPTY" else COLOR_OCCUPIED
    label = "TABLE: FREE" if state == "EMPTY" else "TABLE: OCCUPIED"

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    # Подложка под текст
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 6, y), color, -1)
    cv2.putText(frame, label, (x + 3, y - 5), FONT, 0.55, (255, 255, 255), 2)


def draw_persons(
    frame: np.ndarray,
    boxes: List[BBox],
    track_ids: Optional[List[Optional[int]]] = None,
) -> None:
    """Рисует bbox людей с опциональным track_id."""
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_PERSON, 1)
        if track_ids and track_ids[i] is not None:
            cv2.putText(
                frame, f"#{track_ids[i]}",
                (x1, y1 - 4), FONT, 0.45, COLOR_PERSON, 1,
            )


def draw_hud(
    frame: np.ndarray,
    fps: float,
    frame_idx: int,
    event_count: int,
) -> None:
    """HUD в левом верхнем углу: время и счётчик событий."""
    ts   = frame_idx / fps if fps > 0 else 0
    mm, ss = divmod(int(ts), 60)
    text = f"  {mm:02d}:{ss:02d}   events: {event_count}  "
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    cv2.rectangle(frame, (6, 6), (tw + 10, th + 14), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, th + 8), FONT, 0.5, (220, 220, 220), 1)


# ─────────────────────────────────────────
# Аналитика
# ─────────────────────────────────────────

def compute_statistics(df: pd.DataFrame) -> dict:
    """
    Считает статистику по DataFrame событий.
    Возвращает словарь с ключевыми метриками.
    """
    if df.empty:
        return {}

    stats: dict = {
        "total_events":    len(df),
        "table_empty":     int((df["event"] == EVENT_EMPTY).sum()),
        "table_occupied":  int((df["event"] == EVENT_OCCUPIED).sum()),
        "person_approach": int((df["event"] == EVENT_APPROACH).sum()),
        "wait_times_sec":  [],
        "avg_wait_sec":    0.0,
        "min_wait_sec":    0.0,
        "max_wait_sec":    0.0,
    }

    # Время между TABLE_EMPTY и следующим PERSON_APPROACH
    sorted_df = df.sort_values("timestamp_sec").reset_index(drop=True)
    for _, row in sorted_df.iterrows():
        if row["event"] != EVENT_EMPTY:
            continue
        later = sorted_df[
            (sorted_df["event"] == EVENT_APPROACH) &
            (sorted_df["timestamp_sec"] > row["timestamp_sec"])
        ]
        if not later.empty:
            wait = round(later.iloc[0]["timestamp_sec"] - row["timestamp_sec"], 2)
            stats["wait_times_sec"].append(wait)

    if stats["wait_times_sec"]:
        stats["avg_wait_sec"] = round(float(np.mean(stats["wait_times_sec"])), 2)
        stats["min_wait_sec"] = round(float(np.min(stats["wait_times_sec"])),  2)
        stats["max_wait_sec"] = round(float(np.max(stats["wait_times_sec"])),  2)

    return stats


# ─────────────────────────────────────────
# HTML-дашборд
# ─────────────────────────────────────────

def generate_dashboard(
    df: pd.DataFrame,
    stats: dict,
    video_path: str,
    detector_name: str,
    roi: ROIRect,
    output_path: str = "dashboard.html",
) -> None:
    """Генерирует автономный HTML-дашборд с графиками (Chart.js)."""

    if df.empty:
        logger.warning("DataFrame пуст — дашборд не будет содержать данных.")

    # Данные для графиков
    events_json = df.to_json(orient="records") if not df.empty else "[]"

    wait_labels = [f"#{i+1}" for i in range(len(stats.get("wait_times_sec", [])))]
    wait_values = stats.get("wait_times_sec", [])

    # Timeline: маппинг событий в числа для scatter
    event_color_map = {
        EVENT_EMPTY:    "#22c55e",
        EVENT_OCCUPIED: "#ef4444",
        EVENT_APPROACH: "#f59e0b",
    }
    timeline_datasets = []
    for evt, color in event_color_map.items():
        subset = df[df["event"] == evt] if not df.empty else pd.DataFrame()
        points = [{"x": row["timestamp_sec"], "y": 1}
                  for _, row in subset.iterrows()]
        timeline_datasets.append({
            "label":           evt,
            "data":            points,
            "backgroundColor": color,
            "pointRadius":     8,
            "pointHoverRadius": 11,
        })

    import json
    timeline_json = json.dumps(timeline_datasets)
    wait_labels_json = json.dumps(wait_labels)
    wait_values_json = json.dumps(wait_values)

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Детекция столика — Отчёт</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;800&display=swap" rel="stylesheet">
<style>
  :root {{
    --bg:      #0a0a0f;
    --surface: #13131a;
    --border:  #1e1e2e;
    --accent:  #22c55e;
    --red:     #ef4444;
    --amber:   #f59e0b;
    --text:    #e2e8f0;
    --muted:   #64748b;
    --mono:    'DM Mono', monospace;
    --sans:    'Syne', sans-serif;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    min-height: 100vh;
    padding: 40px 24px 80px;
  }}

  /* ── Header ── */
  .header {{
    max-width: 1100px;
    margin: 0 auto 48px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 28px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .header-title {{
    font-size: clamp(1.6rem, 4vw, 2.6rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.1;
  }}
  .header-title span {{ color: var(--accent); }}
  .header-meta {{
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--muted);
    text-align: right;
    line-height: 1.8;
  }}

  /* ── KPI cards ── */
  .kpi-grid {{
    max-width: 1100px;
    margin: 0 auto 40px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    transition: border-color .2s;
  }}
  .kpi:hover {{ border-color: var(--accent); }}
  .kpi::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--kpi-color, var(--accent));
  }}
  .kpi-value {{
    font-family: var(--mono);
    font-size: 2rem;
    font-weight: 500;
    color: var(--kpi-color, var(--accent));
    line-height: 1;
    margin-bottom: 6px;
  }}
  .kpi-label {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--muted);
  }}

  /* ── Charts ── */
  .charts {{
    max-width: 1100px;
    margin: 0 auto;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }}
  @media (max-width: 720px) {{
    .charts {{ grid-template-columns: 1fr; }}
  }}
  .chart-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
  }}
  .chart-card.wide {{ grid-column: 1 / -1; }}
  .chart-title {{
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: .1em;
    color: var(--muted);
    margin-bottom: 20px;
  }}

  /* ── Event log ── */
  .log-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 0.78rem;
  }}
  .log-table th {{
    text-align: left;
    color: var(--muted);
    font-weight: 400;
    padding: 6px 12px;
    border-bottom: 1px solid var(--border);
  }}
  .log-table td {{
    padding: 7px 12px;
    border-bottom: 1px solid #1a1a28;
  }}
  .log-table tr:last-child td {{ border-bottom: none; }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.7rem;
    font-weight: 500;
  }}
  .badge-empty    {{ background: #052e16; color: var(--accent); }}
  .badge-occupied {{ background: #450a0a; color: var(--red);    }}
  .badge-approach {{ background: #451a03; color: var(--amber);  }}

  /* ── Footer ── */
  .footer {{
    max-width: 1100px;
    margin: 48px auto 0;
    font-family: var(--mono);
    font-size: 0.7rem;
    color: var(--muted);
    text-align: center;
  }}
</style>
</head>
<body>

<header class="header">
  <h1 class="header-title"><br><span>Результат</span></h1>
  <div class="header-meta">
    <div>video: {Path(video_path).name}</div>
    <div>detector: {detector_name}</div>
    <div>roi: x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}</div>
  </div>
</header>

<div class="kpi-grid">
  <div class="kpi" style="--kpi-color: var(--text)">
    <div class="kpi-value">{stats.get("total_events", 0)}</div>
    <div class="kpi-label">Всего событий</div>
  </div>
  <div class="kpi" style="--kpi-color: var(--accent)">
    <div class="kpi-value">{stats.get("table_empty", 0)}</div>
    <div class="kpi-label">Стол пуст</div>
  </div>
  <div class="kpi" style="--kpi-color: var(--red)">
    <div class="kpi-value">{stats.get("table_occupied", 0)}</div>
    <div class="kpi-label">Стол занят</div>
  </div>
  <div class="kpi" style="--kpi-color: var(--amber)">
    <div class="kpi-value">{stats.get("person_approach", 0)}</div>
    <div class="kpi-label">Человек появилось</div>
  </div>
  <div class="kpi" style="--kpi-color: #818cf8">
    <div class="kpi-value">{stats.get("avg_wait_sec", 0)}<small style="font-size:.9rem">s</small></div>
    <div class="kpi-label">Среднее ожидание</div>
  </div>
  <div class="kpi" style="--kpi-color: #38bdf8">
    <div class="kpi-value">{stats.get("min_wait_sec", 0)}<small style="font-size:.9rem">s</small></div>
    <div class="kpi-label">Мин. ожидание</div>
  </div>
  <div class="kpi" style="--kpi-color: #fb923c">
    <div class="kpi-value">{stats.get("max_wait_sec", 0)}<small style="font-size:.9rem">s</small></div>
    <div class="kpi-label">Макс. ожидание</div>
  </div>
</div>

<div class="charts">

  <!-- Timeline событий -->
  <div class="chart-card wide">
    <div class="chart-title">Таймлайн событий</div>
    <canvas id="timelineChart" height="80"></canvas>
  </div>

  <!-- Распределение времён ожидания -->
  <div class="chart-card">
    <div class="chart-title">Времена ожидания (сек)</div>
    <canvas id="waitChart"></canvas>
  </div>

  <!-- Распределение событий по типу -->
  <div class="chart-card">
    <div class="chart-title">Распределение событий</div>
    <canvas id="donutChart"></canvas>
  </div>

  <!-- Лог событий -->
  <div class="chart-card wide">
    <div class="chart-title">Лог событий</div>
    <div style="max-height:320px; overflow-y:auto;">
      <table class="log-table">
        <thead>
          <tr>
            <th>Frame</th>
            <th>Timestamp</th>
            <th>Event</th>
          </tr>
        </thead>
        <tbody id="eventLog"></tbody>
      </table>
    </div>
  </div>

</div>

<div class="footer">
  Сгенерировано автоматически · table_detector
</div>

<script>
const EVENTS = {events_json};
const TIMELINE_DATASETS = {timeline_json};
const WAIT_LABELS = {wait_labels_json};
const WAIT_VALUES = {wait_values_json};

const gridColor  = 'rgba(255,255,255,0.05)';
const tickColor  = '#475569';
const baseFont   = {{ family: 'DM Mono, monospace', size: 11 }};

// ── Timeline ──────────────────────────────────────────────
new Chart(document.getElementById('timelineChart'), {{
  type: 'scatter',
  data: {{ datasets: TIMELINE_DATASETS }},
  options: {{
    responsive: true,
    plugins: {{
      legend: {{ labels: {{ color: '#94a3b8', font: baseFont }} }},
      tooltip: {{
        callbacks: {{
          label: ctx => `${{ctx.dataset.label}} @ ${{ctx.parsed.x}}s`
        }}
      }}
    }},
    scales: {{
      x: {{
        title: {{ display: true, text: 'Время (сек)', color: tickColor, font: baseFont }},
        ticks: {{ color: tickColor, font: baseFont }},
        grid:  {{ color: gridColor }},
      }},
      y: {{
        display: false,
        min: 0.5, max: 1.5,
      }}
    }}
  }}
}});

// ── Wait times bar ────────────────────────────────────────
if (WAIT_VALUES.length > 0) {{
  new Chart(document.getElementById('waitChart'), {{
    type: 'bar',
    data: {{
      labels: WAIT_LABELS,
      datasets: [{{
        label: 'Ожидание (сек)',
        data: WAIT_VALUES,
        backgroundColor: 'rgba(99, 102, 241, 0.7)',
        borderColor:     'rgba(99, 102, 241, 1)',
        borderWidth: 1,
        borderRadius: 4,
      }}]
    }},
    options: {{
      responsive: true,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        x: {{ ticks: {{ color: tickColor, font: baseFont }}, grid: {{ color: gridColor }} }},
        y: {{ ticks: {{ color: tickColor, font: baseFont }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});
}} else {{
  document.getElementById('waitChart').parentElement.innerHTML +=
    '<p style="color:#475569;font-size:.8rem;margin-top:12px">Нет данных о временах ожидания</p>';
}}

// ── Donut ─────────────────────────────────────────────────
const eventCounts = {{}};
EVENTS.forEach(e => {{ eventCounts[e.event] = (eventCounts[e.event] || 0) + 1; }});
new Chart(document.getElementById('donutChart'), {{
  type: 'doughnut',
  data: {{
    labels: Object.keys(eventCounts),
    datasets: [{{
      data: Object.values(eventCounts),
      backgroundColor: ['#22c55e', '#ef4444', '#f59e0b', '#818cf8'],
      borderWidth: 0,
      hoverOffset: 6,
    }}]
  }},
  options: {{
    responsive: true,
    plugins: {{
      legend: {{
        position: 'bottom',
        labels: {{ color: '#94a3b8', font: baseFont, padding: 16 }}
      }}
    }}
  }}
}});

// ── Event log table ───────────────────────────────────────
const badgeClass = {{
  TABLE_EMPTY:    'badge-empty',
  TABLE_OCCUPIED: 'badge-occupied',
  PERSON_APPROACH: 'badge-approach',
}};
const tbody = document.getElementById('eventLog');
EVENTS.forEach(e => {{
  const tr = document.createElement('tr');
  tr.innerHTML = `
    <td>${{e.frame}}</td>
    <td>${{e.timestamp_sec}}s</td>
    <td><span class="badge ${{badgeClass[e.event] || ''}}">${{e.event}}</span></td>
  `;
  tbody.appendChild(tr);
}});
</script>

</body>
</html>"""

    Path(output_path).write_text(html, encoding="utf-8")
    logger.info("Дашборд сохранён: %s", output_path)


# ─────────────────────────────────────────
# Основной пайплайн
# ─────────────────────────────────────────

class VideoProcessor:
    """
    Основной класс обработки видео.
    Инкапсулирует чтение видео, детекцию, управление
    состоянием и запись результата.
    """

    def __init__(
        self,
        video_path: str,
        output_path: str  = "output.mp4",
        report_path: str  = "report.txt",
        dashboard_path: str = "dashboard.html",
        frames_dir: str   = "frames",
    ) -> None:
        self.video_path     = video_path
        self.output_path    = output_path
        self.report_path    = report_path
        self.dashboard_path = dashboard_path
        self.frames_dir     = Path(frames_dir)
        self.frames_dir.mkdir(exist_ok=True)

        self._detector = build_detector()

    def _open_video(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть видео: {self.video_path}")
        return cap

    def _select_roi(self, frame: np.ndarray) -> ROIRect:
        """Открывает окно выбора ROI. На Windows добавляет waitKey-flush."""
        cv2.namedWindow("Выберите зону столика", cv2.WINDOW_NORMAL)
        cv2.imshow("Выберите зону столика", frame)
        cv2.waitKey(1)  # flush для Windows
        logger.info("Выберите зону столика мышью, затем нажмите ENTER или SPACE.")
        roi = cv2.selectROI(
            "Выберите зону столика", frame,
            fromCenter=False, showCrosshair=True,
        )
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        if roi == (0, 0, 0, 0) or roi[2] == 0 or roi[3] == 0:
            h, w = frame.shape[:2]
            roi = (w // 3, h // 3, w // 3, h // 3)
            logger.warning("ROI не выбран — используется центральная треть кадра.")

        logger.info("ROI: x=%d y=%d w=%d h=%d", *roi)
        return roi  # type: ignore[return-value]

    def run(self) -> Tuple[pd.DataFrame, dict]:
        """
        Запускает полный пайплайн обработки.
        Возвращает (DataFrame событий, словарь статистики).
        """
        cap = self._open_video()
        try:
            return self._process(cap)
        finally:
            cap.release()

    def _process(
        self, cap: cv2.VideoCapture
    ) -> Tuple[pd.DataFrame, dict]:
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info("Видео: %dx%d  %.1f fps  %d кадров", width, height, fps, total_frames)

        # Выбор ROI
        ret, first_frame = cap.read()
        if not ret:
            raise RuntimeError("Не удалось прочитать первый кадр.")
        roi = self._select_roi(first_frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out    = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise RuntimeError(f"Не удалось создать файл: {self.output_path}")

        state_machine = TableStateMachine(fps)
        events: List[Event] = []
        frame_idx = 0

        supports_track_ids = isinstance(self._detector, YOLODetector)

        logger.info("Начало обработки...")
        t_start = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = frame_idx / fps

                # Детекция
                if supports_track_ids:
                    detections  = self._detector.detect_with_ids(frame)  # type: ignore[attr-defined]
                    person_boxes = [d[0] for d in detections]
                    track_ids    = [d[1] for d in detections]
                else:
                    person_boxes = self._detector.detect(frame)
                    track_ids    = [None] * len(person_boxes)

                # Обновление автомата состояний
                event = state_machine.update(frame_idx, timestamp, person_boxes, roi)
                if event is not None:
                    event.track_ids = [t for t in track_ids if t is not None]
                    events.append(event)
                    logger.debug(
                        "Событие: %s  t=%.2fs  frame=%d",
                        event.event, event.timestamp_sec, event.frame,
                    )
                    # Сохраняем скриншот при каждом событии
                    screenshot = frame.copy()
                    draw_roi_box(screenshot, roi, state_machine.state)
                    draw_persons(screenshot, person_boxes, track_ids)
                    shot_path = self.frames_dir / f"{event.event}_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(shot_path), screenshot)

                # Визуализация
                draw_persons(frame, person_boxes, track_ids)
                draw_roi_box(frame, roi, state_machine.state)
                draw_hud(frame, fps, frame_idx, len(events))
                out.write(frame)

                frame_idx += 1
                if frame_idx % 200 == 0:
                    pct = frame_idx / max(total_frames, 1) * 100
                    logger.info("  %.1f%%  кадр %d/%d  (%.1fs)", pct, frame_idx, total_frames, time.time() - t_start)

        finally:
            out.release()

        logger.info("Видео сохранено: %s", self.output_path)

        # Сборка DataFrame
        df = pd.DataFrame([
            {
                "frame":         e.frame,
                "timestamp_sec": e.timestamp_sec,
                "event":         e.event,
                "track_ids":     str(e.track_ids),
            }
            for e in events
        ])

        stats = compute_statistics(df)
        self._print_stats(stats)
        self._write_report(df, stats, roi)
        generate_dashboard(
            df, stats, self.video_path,
            self._detector.name, roi, self.dashboard_path,
        )

        return df, stats

    def _print_stats(self, stats: dict) -> None:
        logger.info("──── Статистика ────")
        logger.info("  Всего событий:          %d",   stats.get("total_events", 0))
        logger.info("  TABLE_EMPTY:            %d",   stats.get("table_empty", 0))
        logger.info("  TABLE_OCCUPIED:         %d",   stats.get("table_occupied", 0))
        logger.info("  PERSON_APPROACH:        %d",   stats.get("person_approach", 0))
        logger.info("  Среднее время задержки: %.2fs", stats.get("avg_wait_sec", 0))
        logger.info("  Мин. время задержки:    %.2fs", stats.get("min_wait_sec", 0))
        logger.info("  Макс. время задержки:   %.2fs", stats.get("max_wait_sec", 0))

    def _write_report(
        self, df: pd.DataFrame, stats: dict, roi: ROIRect
    ) -> None:
        lines = [
            "=== Отчёт: детекция уборки столиков ===\n",
            f"Видео:    {self.video_path}",
            f"Детектор: {self._detector.name}",
            f"ROI:      x={roi[0]} y={roi[1]} w={roi[2]} h={roi[3]}\n",
            "── Статистика ──",
            f"  Всего событий:          {stats.get('total_events', 0)}",
            f"  TABLE_EMPTY:            {stats.get('table_empty', 0)}",
            f"  TABLE_OCCUPIED:         {stats.get('table_occupied', 0)}",
            f"  PERSON_APPROACH:        {stats.get('person_approach', 0)}",
            f"  Среднее время задержки: {stats.get('avg_wait_sec', 0)} сек",
            f"  Мин. время задержки:    {stats.get('min_wait_sec', 0)} сек",
            f"  Макс. время задержки:   {stats.get('max_wait_sec', 0)} сек",
            f"  Все замеры (сек):       {stats.get('wait_times_sec', [])}",
            "\n── Лог событий ──",
        ]
        if not df.empty:
            lines.append(df.to_string(index=False))

        Path(self.report_path).write_text("\n".join(lines), encoding="utf-8")
        logger.info("Отчёт сохранён: %s", self.report_path)


# ─────────────────────────────────────────
# Точка входа
# ─────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Детекция уборки столиков по видео",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video",      required=True,           help="Путь к входному видео")
    p.add_argument("--output",     default="output.mp4",    help="Путь к выходному видео")
    p.add_argument("--report",     default="report.txt",    help="Путь к текстовому отчёту")
    p.add_argument("--dashboard",  default="dashboard.html",help="Путь к HTML-дашборду")
    p.add_argument("--frames-dir", default="frames",        help="Папка для скриншотов событий")
    p.add_argument("--debug",      action="store_true",     help="Подробный DEBUG-лог")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.debug:
        logging.getLogger("table_detector").setLevel(logging.DEBUG)

    if not Path(args.video).exists():
        logger.error("Файл не найден: %s", args.video)
        sys.exit(1)

    processor = VideoProcessor(
        video_path     = args.video,
        output_path    = args.output,
        report_path    = args.report,
        dashboard_path = args.dashboard,
        frames_dir     = args.frames_dir,
    )

    df, stats = processor.run()

    print("\n✅ Готово!")
    print(f"   Детектор:               {processor._detector.name}")
    print(f"   Среднее время задержки: {stats.get('avg_wait_sec', 0)} сек")
    print(f"   Выходное видео:         {args.output}")
    print(f"   HTML-дашборд:           {args.dashboard}")
    print(f"   Отчёт:                  {args.report}")
    print(f"   Скриншоты событий:      {args.frames_dir}/")


if __name__ == "__main__":
    main()