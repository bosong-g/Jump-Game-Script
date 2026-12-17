"""《跳一跳》画面识别：背景建模、棋子定位、目标平台顶面定位。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np


@dataclass
class Piece:
    x: float
    y: float  # 棋子底部中心
    bbox: tuple[int, int, int, int]
    area: int
    mask: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class Target:
    x: float
    y: float  # 平台顶面中心
    fg_bbox: tuple[int, int, int, int]
    color_bbox: tuple[int, int, int, int]
    seed_color: tuple[float, float, float]
    method: str  # "color" 或 "geometry"
    tolerance: int
    area: int
    plateau: Optional[tuple[int, int, int, int]] = None  # (y, left, right, width)
    color_center: Optional[tuple[float, float]] = None
    geom_center: Optional[tuple[float, float]] = None
    geom_bbox: Optional[tuple[int, int, int, int]] = None


@dataclass
class Detection:
    ok: bool = False
    piece: Optional[Piece] = None
    target: Optional[Target] = None
    brightness: float = 0.0
    reason: str = ""
    components: list[dict] = field(default_factory=list)


def estimate_background(img: np.ndarray) -> np.ndarray:
    """把浅色渐变背景拟合为“每一行的颜色”，返回 (H, 1, 3) 的 BGR 背景图。"""
    h, w = img.shape[:2]
    im = img.astype(np.float32)
    strip = max(4, min(10, w // 40))
    cols = list(range(0, strip)) + list(range(w - strip, w))
    med = np.median(im[:, cols, :], axis=1)  # (H, 3)
    y0, y1 = int(h * 0.15), int(h * 0.96)
    if y1 <= y0 + 4:
        y0, y1 = 0, h
    ys = np.arange(y0, y1)
    design = np.vstack([ys, np.ones_like(ys)]).T
    valid = np.ones(len(ys), dtype=bool)
    coef = None
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(design[valid], med[ys][valid], rcond=None)
        residual = np.max(np.abs(med[ys] - design @ coef), axis=1)
        new_valid = residual < 8.0
        if not new_valid.any():
            break
        if np.array_equal(new_valid, valid):
            break
        valid = new_valid
    if coef is None or valid.sum() < len(ys) * 0.2:
        coef, *_ = np.linalg.lstsq(design, med[ys], rcond=None)
    all_y = np.arange(h, dtype=np.float32)
    bg = all_y[:, None] * coef[0][None, :] + coef[1][None, :]
    return bg.astype(np.float32)[:, None, :]


def _extract_components(mask: np.ndarray, min_area: int = 1) -> tuple[np.ndarray, list[dict]]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    comps: list[dict] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        comps.append(
            {
                "label": i,
                "area": area,
                "x": int(stats[i, cv2.CC_STAT_LEFT]),
                "y": int(stats[i, cv2.CC_STAT_TOP]),
                "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
                "cx": float(centroids[i][0]),
                "cy": float(centroids[i][1]),
            }
        )
    return labels, comps


def _cluster_piece_parts(comps: list[dict], w: int, h: int) -> list[dict]:
    """把棋子的头部、身体等深蓝色部件合并为棋子簇。"""
    clusters: list[dict] = []
    for c in sorted(comps, key=lambda t: -t["area"]):
        merged = False
        for cl in clusters:
            overlap = min(c["x"] + c["w"], cl["x2"]) - max(c["x"], cl["x1"])
            smaller_width = max(1, min(c["w"], cl["x2"] - cl["x1"]))
            # 只合并真正上下相邻、横向重叠明显的部件。用边界框去“蹭”一下
            # 不能算相连，否则平台/背景的蓝色阴影会被并进棋子。
            x_ok = overlap >= max(2.0, smaller_width * 0.25)
            vertical_gap = max(0, c["y"] - cl["y2"], cl["y1"] - (c["y"] + c["h"]))
            y_ok = vertical_gap <= h * 0.025
            if x_ok and y_ok:
                cl["parts"].append(c)
                cl["x1"] = min(cl["x1"], c["x"])
                cl["y1"] = min(cl["y1"], c["y"])
                cl["x2"] = max(cl["x2"], c["x"] + c["w"])
                cl["y2"] = max(cl["y2"], c["y"] + c["h"])
                cl["area"] += c["area"]
                cl["cx"] = (cl["x1"] + cl["x2"]) / 2.0
                merged = True
                break
        if not merged:
            clusters.append(
                {
                    "parts": [c],
                    "x1": c["x"],
                    "y1": c["y"],
                    "x2": c["x"] + c["w"],
                    "y2": c["y"] + c["h"],
                    "area": c["area"],
                    "cx": c["cx"],
                }
            )
    return clusters


def _select_piece_component(
    labels: np.ndarray,
    comps: list[dict],
    sat: np.ndarray,
    val: np.ndarray,
    h: int,
    w: int,
) -> Optional[Piece]:
    """从蓝色候选部件中挑出棋子，并生成“头部+身体”的棋子簇。"""
    # 背景阴影可能是和棋子相近的蓝色，但棋子本身非常暗且饱和度高。
    # 按部件统计亮度和饱和度，剔除大片阴影，避免它们被当成棋子的头/身体。
    piece_comps: list[dict] = []
    for c in comps:
        component_pixels = labels == c["label"]
        median_v = float(np.median(val[component_pixels]))
        median_s = float(np.median(sat[component_pixels]))
        if median_v <= 145.0 and median_s >= 65.0:
            piece_comps.append(c)
    if not piece_comps:
        return None
    clusters = _cluster_piece_parts(piece_comps, w, h)
    candidates: list[dict] = []
    min_area = max(150, int(w * h * 0.0008))
    max_area = int(w * h * 0.015)
    for cl in clusters:
        width = cl["x2"] - cl["x1"]
        height = cl["y2"] - cl["y1"]
        if width <= 0 or height <= 0:
            continue
        if not (min_area <= cl["area"] <= max_area):
            continue
        if not (w * 0.02 <= width <= w * 0.14):
            continue
        if not (h * 0.045 <= height <= h * 0.24):
            continue
        # 棋子是“头 + 身体”的竖长形，平台上的蓝色块通常更扁/更宽
        if height < width * 1.4:
            continue
        if not (h * 0.40 <= cl["y2"] <= h * 0.95):
            continue
        candidates.append(cl)
    if not candidates:
        return None
    candidates.sort(key=lambda c: -c["area"])
    cl = candidates[0]
    part_labels = [int(p["label"]) for p in cl["parts"]]
    piece_mask = np.isin(labels, part_labels).astype(np.uint8)
    # 把棋子边缘的暗色/高光描边一起抹掉，避免它在下一次目标检测里被当成“画面最上方的大物体”
    piece_mask = cv2.dilate(piece_mask, np.ones((7, 7), np.uint8))
    return Piece(
        x=(cl["x1"] + cl["x2"]) / 2.0,
        y=float(cl["y2"]),
        bbox=(int(cl["x1"]), int(cl["y1"]), int(cl["x2"] - cl["x1"]), int(cl["y2"] - cl["y1"])),
        area=int(cl["area"]),
        mask=piece_mask,
    )


def find_piece(img: np.ndarray) -> Optional[Piece]:
    """通过棋子特有的深蓝紫色定位棋子，返回其底部中心。

    先使用更严格的暗色/高饱和度阈值，避免蓝色主题的背景阴影混入；
    如果严格阈值下没有识别到棋子，再放宽阈值重试。
    """
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    blue_hue = (hue >= 95) & (hue <= 155)
    variants = [
        (sat > 65) & (val < 145),   # 严格：先排除蓝色阴影
        (sat > 45) & (val < 180),   # 宽松：备用，部件级过滤仍会剔除阴影
    ]
    y_start = int(h * 0.25)
    y_end = int(h * 0.95)
    x_margin = max(2, w // 100)
    for chroma in variants:
        mask = (blue_hue & chroma).astype(np.uint8)
        mask[:y_start, :] = 0
        mask[y_end:, :] = 0
        mask[:, :x_margin] = 0
        mask[:, w - x_margin :] = 0
        labels, comps = _extract_components(mask, min_area=20)
        if not comps:
            continue
        piece = _select_piece_component(labels, comps, sat, val, h, w)
        if piece is not None:
            return piece
    return None


def _geometric_center_from_silhouette(
    ys: np.ndarray,
    xs: np.ndarray,
    y_top: int,
    x_top: float,
    h: int,
    w: int,
) -> Optional[dict]:
    """用平台右侧轮廓估计顶面中心。

    平台右侧轮廓（阴影通常在左侧）会从顶角向右扩张，到顶面右角后变为竖直边。
    取右边界第一次持续不再增长的行的 y，即为顶面中心的 y；x 用顶角 x。
    """
    y_limit = min(int(ys.max()), y_top + max(8, int(h * 0.25)))
    edge: list[tuple[int, int]] = []
    for yy in range(y_top, y_limit + 1):
        row = xs[ys == yy]
        if len(row):
            edge.append((yy, int(row.max())))
    if len(edge) < 6:
        return None
    initial_x = edge[0][1]
    # 小圆柱平台顶面很窄，从顶角到最宽处可能只有几个像素；阈值要比大平台小。
    min_growth = max(4.0, w * 0.015)
    plateau_len = 4
    running_max = initial_x
    for i in range(1, len(edge) - plateau_len + 1):
        running_max = max(running_max, edge[i][1])
        if running_max - initial_x < min_growth:
            continue
        window = edge[i : i + plateau_len]
        max_right = max(v for _, v in window)
        if max_right - min(v for _, v in window) > 1:
            continue
        # 取窗口里第一次达到最大右边界的位置，比取窗口第一行更接近真正的“右角”所在行
        center_y, right_x = next((yy, xx) for yy, xx in window if xx == max_right)
        half_height = center_y - y_top
        if half_height < max(2, h * 0.005):
            continue
        if half_height > h * 0.11:
            # 正常平台顶面不会在高点下方这么远才到“右角”。
            # 两个平台靠得很近、前景连成一块时，右边界常被另一个平台带偏，宁可不采用几何结果。
            return None
        if right_x >= w - 2:
            # 顶面右角被屏幕右边缘截断，几何估计不可靠
            return None
        half_width = max(1.0, right_x - x_top)
        left_x = max(0, int(round(x_top - half_width)))
        top_face_h = max(1, int(round((center_y - y_top) * 2)))
        geom_bbox = (
            left_x,
            y_top,
            min(w - 1, int(round(x_top + half_width))) - left_x,
            min(h - 1, y_top + top_face_h) - y_top,
        )
        return {
            "center": (x_top, float(center_y)),
            "plateau": (center_y, left_x, right_x, right_x - left_x + 1),
            "geom_bbox": geom_bbox,
        }
    return None


def _component_center_from_color(
    img: np.ndarray,
    seed_color: np.ndarray,
    seed_x: int,
    seed_y: int,
    tolerance: int,
    min_area: int,
    max_area: int,
) -> Optional[dict]:
    h, w = img.shape[:2]
    diff = np.max(np.abs(img.astype(np.float32) - seed_color.reshape(1, 1, 3)), axis=2)
    mask = (diff <= tolerance).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    label = int(labels[seed_y, seed_x])
    if label == 0:
        # 种子点恰好落在抗锯齿边缘时，在附近找同一颜色的像素
        r = 4
        y0, y1 = max(0, seed_y - r), min(h, seed_y + r + 1)
        x0, x1 = max(0, seed_x - r), min(w, seed_x + r + 1)
        sub = labels[y0:y1, x0:x1]
        ys, xs = np.where(sub > 0)
        if len(xs) == 0:
            return None
        label = int(sub[ys[0], xs[0]])
    area = int(stats[label, cv2.CC_STAT_AREA])
    if not (min_area <= area <= max_area):
        return None
    x0, y0, bw, bh = (int(v) for v in stats[label, :4])
    ys, xs = np.where(labels == label)
    if len(xs) == 0:
        return None
    widths: list[tuple[int, int, int, int]] = []
    for yy in range(y0, y0 + bh):
        row = xs[ys == yy]
        if len(row):
            widths.append((yy, int(row.min()), int(row.max()), int(row.max() - row.min() + 1)))
    if not widths:
        return None
    max_width = max(t[3] for t in widths)
    plateau = next((t for t in widths if t[3] >= max_width - 1), widths[0])
    if not (w * 0.04 <= plateau[3] <= w * 0.95):
        return None
    center = ((plateau[1] + plateau[2]) / 2.0, float(plateau[0]))
    return {
        "center": center,
        "bbox_center": (x0 + bw / 2.0, y0 + bh / 2.0),
        "bbox": (x0, y0, bw, bh),
        "area": area,
        "plateau": plateau,
    }


def find_target(
    img: np.ndarray,
    base_tolerance: int = 12,
    ignore_mask: Optional[np.ndarray] = None,
    piece_y: Optional[float] = None,
    min_above_piece: float = 0.0,
) -> tuple[Optional[Target], str, np.ndarray, list[dict]]:
    """找到“下一个平台”的顶面中心。返回 (Target/None, 失败原因, 前景标签图, 前景组件)。

    ignore_mask 用来排除棋子本身：两个平台靠得很近时，棋子可能比目标平台的
    最高点还高，如果不先去掉棋子，就会把棋子自己当成“最上方的平台”。
    程序还会从上到下尝试各个候选平台，跳过中心不在棋子上方的当前平台。
    """
    h, w = img.shape[:2]
    bg = estimate_background(img)
    diff = np.max(np.abs(img.astype(np.float32) - bg), axis=2)
    fg = (diff > 12.0).astype(np.uint8)
    y_start = int(h * 0.16)
    fg[:y_start, :] = 0
    fg[int(h * 0.96) :, :] = 0
    x_margin = max(2, w // 160)
    fg[:, :x_margin] = 0
    fg[:, w - x_margin :] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if ignore_mask is not None and ignore_mask.shape[:2] == fg.shape:
        fg[ignore_mask > 0] = 0
    labels, comps = _extract_components(fg, min_area=100)

    min_area = max(700, int(w * h * 0.0035))
    big = []
    for c in comps:
        if c["area"] < min_area:
            continue
        # 左上角的分数数字属于 UI，不能当作平台
        if c["x"] + c["w"] <= w * 0.42 and c["y"] + c["h"] <= h * 0.25:
            continue
        big.append(c)
    if not big:
        return None, "画面中没有找到足够大的目标平台", labels, comps

    color_min_area = max(200, int(w * h * 0.0012))
    color_max_area = int(w * h * 0.25)
    tolerances = [base_tolerance]
    for delta in (-2, 2, 4, -4, 6):
        t = base_tolerance + delta
        if 3 <= t <= 30 and t not in tolerances:
            tolerances.append(t)

    rejected_below_piece = False
    last_reason = "找到了平台，但无法稳定识别其顶面"

    # 正常情况下目标平台在画面最上方；但两个平台靠得很近时，当前平台的
    # 顶部轮廓可能比目标还高。按从上到下逐个候选尝试，跳过中心在棋子下方的当前平台。
    for top_comp in sorted(big, key=lambda c: c["y"])[:6]:
        target_label = top_comp["label"]
        ys, xs = np.where(labels == target_label)
        if len(xs) == 0:
            continue
        y_top = int(ys.min())
        top_xs = xs[ys == y_top]
        x_top = float(np.median(top_xs))

        # 在下移几行后，取平台顶面的颜色作为种子
        seed_y = None
        seed_x = None
        seed_left = seed_right = 0
        for yy in range(y_top, min(h, y_top + max(4, int(h * 0.06)))):
            row = xs[ys == yy]
            if len(row) >= max(6, w // 60):
                seed_y = yy
                seed_left, seed_right = int(row.min()), int(row.max())
                seed_x = int((seed_left + seed_right) / 2)
                break
        if seed_y is None:
            seed_y, seed_x = min(h - 1, y_top + 2), int(round(x_top))
            seed_left, seed_right = seed_x, seed_x
        patch_w = max(1, min(2, (seed_right - seed_left) // 4))
        patch = img[
            seed_y : min(h, seed_y + 3),
            max(0, seed_x - patch_w) : min(w, seed_x + patch_w + 1),
        ].reshape(-1, 3)
        seed_color = np.median(patch, axis=0).astype(np.float32)

        geom = _geometric_center_from_silhouette(ys, xs, y_top, x_top, h, w)

        chosen = None
        for tol in tolerances:
            result = _component_center_from_color(
                img, seed_color, seed_x, seed_y, tol, color_min_area, color_max_area
            )
            if result is not None:
                chosen = (tol, result)
                break
        color_result = chosen[1] if chosen is not None else None
        chosen_tol = chosen[0] if chosen is not None else 0
        if color_result is None and geom is None:
            last_reason = "找到了平台，但无法稳定识别其顶面"
            continue

        color_center = color_result["center"] if color_result is not None else None
        geom_center = geom["center"] if geom is not None else None
        use_geometry = False
        if geom_center is not None:
            if color_center is None:
                use_geometry = True
            else:
                dx = abs(geom_center[0] - color_center[0])
                dy = abs(geom_center[1] - color_center[1])
                # 顶面单色时两种方法通常相差 1~3px；多色顶面（例如魔方）时
                # 颜色只会命中其中一块，和轮廓中心差得较远，此时以轮廓为准。
                if dx > max(4.0, w * 0.02) or dy > max(5.0, h * 0.018):
                    use_geometry = True
        if use_geometry and geom is not None:
            x, y = geom_center
            plateau = geom["plateau"]
            method = "geometry"
            bbox_for_debug = geom["geom_bbox"]
        elif color_result is not None:
            x, y = color_center
            plateau = color_result["plateau"]
            method = "color"
            bbox_for_debug = color_result["bbox"]
        else:
            continue

        if piece_y is not None and y >= piece_y - min_above_piece:
            rejected_below_piece = True
            continue

        target = Target(
            x=float(x),
            y=float(y),
            fg_bbox=(top_comp["x"], top_comp["y"], top_comp["w"], top_comp["h"]),
            color_bbox=bbox_for_debug,
            seed_color=tuple(float(v) for v in seed_color),
            method=method,
            tolerance=int(chosen_tol),
            area=int(color_result["area"]) if color_result is not None else 0,
            plateau=plateau,
            color_center=(float(color_center[0]), float(color_center[1])) if color_center else None,
            geom_center=(float(geom_center[0]), float(geom_center[1])) if geom_center else None,
            geom_bbox=geom["geom_bbox"] if geom is not None else None,
        )
        return target, "", labels, comps

    if rejected_below_piece:
        return (
            None,
            "只识别到不在棋子前上方的平台（可能两个平台太近，或画面未稳定）",
            labels,
            comps,
        )
    return None, last_reason, labels, comps


class Detector:
    def __init__(self, color_tolerance: int = 12, min_brightness: float = 145.0):
        self.color_tolerance = int(color_tolerance)
        self.min_brightness = float(min_brightness)

    def detect(self, img: np.ndarray) -> Detection:
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        det = Detection(brightness=brightness)
        if brightness < self.min_brightness:
            det.reason = "画面偏暗，可能游戏已经结束或出现了弹窗"
            return det
        piece = find_piece(img)
        if piece is None:
            det.reason = "没有找到棋子（请确认《跳一跳》正处于游戏画面中）"
            return det
        target, reason, _labels, comps = find_target(
            img,
            self.color_tolerance,
            ignore_mask=piece.mask,
            piece_y=piece.y,
            min_above_piece=h * 0.01,
        )
        det.components = comps
        if target is None:
            det.piece = piece
            det.reason = reason
            return det
        if target.y >= piece.y - h * 0.01:
            det.piece = piece
            det.reason = "识别到的目标位于棋子下方，可能不在正常游戏画面"
            return det
        det.piece = piece
        det.target = target
        det.ok = True
        return det


def annotate(img: np.ndarray, det: Detection, hold_ms: Optional[float] = None) -> np.ndarray:
    out = img.copy()
    if det.piece is not None:
        x, y, w, h = det.piece.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 1)
        base = (int(round(det.piece.x)), int(round(det.piece.y)))
        cv2.circle(out, base, 3, (0, 255, 0), -1)
    if det.target is not None:
        if det.target.method == "geometry" and det.target.geom_bbox is not None:
            x, y, w, h = det.target.geom_bbox
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 165, 255), 1)
        else:
            x, y, w, h = det.target.color_bbox
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 1)
        center = (int(round(det.target.x)), int(round(det.target.y)))
        cv2.drawMarker(out, center, (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
        if det.target.color_center is not None and det.target.method == "geometry":
            cc = (int(round(det.target.color_center[0])), int(round(det.target.color_center[1])))
            cv2.circle(out, cc, 3, (255, 160, 0), 1)
        if det.target.plateau is not None:
            py, left, right, _ = det.target.plateau
            cv2.line(out, (left, py), (right, py), (255, 0, 255), 1)
    if det.piece is not None and det.target is not None:
        p1 = (int(round(det.piece.x)), int(round(det.piece.y)))
        p2 = (int(round(det.target.x)), int(round(det.target.y)))
        cv2.line(out, p1, p2, (0, 255, 255), 1)
        distance = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
        text = f"dist={distance:.1f}px method={det.target.method}"
        if hold_ms is not None:
            text += f" hold={hold_ms:.0f}ms"
        cv2.putText(out, text, (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, text, (6, out.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return out
