#!/usr/bin/env python3
"""微信电脑版《跳一跳》自动跳跃程序。

运行前请先打开微信里的《跳一跳》小程序，并停留在游戏画面中。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"
DEBUG_DIR = BASE_DIR / "debug"

try:
    import cv2
    import numpy as np
    from jumper import winapi
    from jumper.vision import Detector, annotate
except ModuleNotFoundError as exc:  # 依赖缺失时给出友好提示
    print(f"缺少依赖模块：{exc.name}")
    print("请先在程序目录执行：python -m pip install -r requirements.txt")
    raise SystemExit(1)


@dataclass
class Settings:
    window_title: str = "跳一跳"
    # 默认使用非线性模型（短距离近似线性、长距离逐步缩短单位按压时间，更利于落在中心）。
    # press_coefficient_ms_per_px 仅在 jump_model="linear" 时使用。
    jump_model: str = "nonlinear"
    press_coefficient_ms_per_px: float = 4.70
    reference_width: int = 328
    # 标定宽度下棋子的头部直径（像素）以及最终按住时长的微调系数
    head_diameter_px: float = 18.0
    hold_scale: float = 1.0
    color_tolerance: int = 12
    min_game_brightness: float = 145.0
    min_hold_ms: float = 45.0
    max_hold_ms: float = 1600.0
    start_delay_s: float = 3.0
    landing_wait_s: float = 1.3
    stability_timeout_s: float = 5.0
    stability_gap_s: float = 0.16
    stability_tolerance_px: float = 3.0
    press_x_ratio: float = 0.5
    press_y_ratio: float = 0.80
    debug: bool = False

    def update(self, data: dict, warn_unknown: bool = True) -> None:
        names = {f.name for f in fields(self)}
        if warn_unknown:
            unknown = sorted(set(data) - names)
            if unknown:
                print("配置文件中以下字段未知，已忽略：" + ", ".join(unknown))
        for f in fields(self):
            if f.name not in data:
                continue
            value = data[f.name]
            current = getattr(self, f.name)
            try:
                if isinstance(current, bool):
                    if not isinstance(value, bool):
                        raise ValueError("应为 true/false")
                    setattr(self, f.name, value)
                elif isinstance(current, int):
                    value = int(value)
                    setattr(self, f.name, value)
                elif isinstance(current, float):
                    value = float(value)
                    setattr(self, f.name, value)
                else:
                    setattr(self, f.name, str(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"配置项 {f.name} 的值 {value!r} 无效：{exc}") from exc
        self.validate()

    def validate(self) -> None:
        if not self.window_title.strip():
            raise ValueError("window_title 不能为空")
        if self.jump_model not in ("nonlinear", "linear"):
            raise ValueError('jump_model 只能是 "nonlinear" 或 "linear"')
        if not (0.2 <= self.press_coefficient_ms_per_px <= 30.0):
            raise ValueError("press_coefficient_ms_per_px 应在 0.2 ~ 30 之间")
        if self.reference_width < 50:
            raise ValueError("reference_width 应不小于 50")
        if not (5.0 <= self.head_diameter_px <= 100.0):
            raise ValueError("head_diameter_px 应在 5 ~ 100 之间")
        if not (0.5 <= self.hold_scale <= 1.5):
            raise ValueError("hold_scale 应在 0.5 ~ 1.5 之间")
        if not (3 <= self.color_tolerance <= 40):
            raise ValueError("color_tolerance 应在 3 ~ 40 之间")
        if not (0 <= self.min_game_brightness <= 255):
            raise ValueError("min_game_brightness 应在 0 ~ 255 之间")
        if self.min_hold_ms < 0 or self.max_hold_ms <= self.min_hold_ms:
            raise ValueError("按压时间上下限设置不正确")
        if not (0 <= self.start_delay_s <= 30):
            raise ValueError("start_delay_s 应在 0 ~ 30 之间")
        if not (0 <= self.landing_wait_s <= 10):
            raise ValueError("landing_wait_s 应在 0 ~ 10 之间")
        if self.stability_timeout_s <= 0.2:
            raise ValueError("stability_timeout_s 应大于 0.2")
        if not (0.02 <= self.stability_gap_s <= 1.0):
            raise ValueError("stability_gap_s 应在 0.02 ~ 1.0 之间")
        if self.stability_tolerance_px <= 0:
            raise ValueError("stability_tolerance_px 应大于 0")
        if not (0.0 <= self.press_x_ratio <= 1.0):
            raise ValueError("press_x_ratio 应在 0 ~ 1 之间")
        if not (0.0 <= self.press_y_ratio <= 1.0):
            raise ValueError("press_y_ratio 应在 0 ~ 1 之间")
        if self.press_y_ratio < 0.3:
            raise ValueError("press_y_ratio 太小，可能会点到小程序顶部按钮")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="微信电脑版《跳一跳》自动跳跃程序",
        epilog="运行时：ESC 退出，F8 暂停/继续。开始后请勿移动鼠标、不要遮挡或切走游戏窗口。",
    )
    parser.add_argument("--list-windows", action="store_true", help="列出所有带标题的可见窗口，便于确认游戏窗口")
    parser.add_argument("--preview", action="store_true", help="只截屏并识别一次，不按键；会保存识别结果图")
    parser.add_argument("--steps", type=int, default=0, help="最多跳多少次，0 表示一直跳到游戏结束")
    parser.add_argument("--debug", action="store_true", help="保存每一跳的识别标注图到 debug 目录")
    parser.add_argument("--window-title", default=None, help="游戏窗口标题包含的关键字，默认“跳一跳”")
    parser.add_argument(
        "--model",
        choices=("nonlinear", "linear"),
        default=None,
        help="按压模型，默认 nonlinear（长距离更准，推荐）",
    )
    parser.add_argument("--scale", type=float, default=None, help="最终按压时长整体缩放系数，微调中心落点")
    parser.add_argument(
        "--coefficient",
        type=float,
        default=None,
        help="线性模式的按压系数（毫秒/像素），仅 --model linear 时生效",
    )
    parser.add_argument("--delay", type=float, default=None, help="覆盖开局倒计时秒数")
    parser.add_argument("--config", type=Path, default=None, help="指定配置文件路径")
    return parser.parse_args(argv)


def load_settings(config_path: Optional[Path]) -> Settings:
    settings = Settings()
    path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    if path.exists():
        try:
            with path.open("r", encoding="utf-8-sig") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("配置文件根节点必须是 JSON 对象")
            settings.update(data)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"读取配置失败（{path}）：{exc}") from exc
    else:
        settings.validate()
    return settings


def save_png(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("图片编码失败")
    buf.tofile(str(path))


def make_debug_path(prefix: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return DEBUG_DIR / f"{prefix}_{stamp}.png"


class Hotkeys:
    """轮询全局热键。GetAsyncKeyState 不抢占游戏本身的输入。"""

    def __init__(self) -> None:
        self.paused = False
        self.stop_requested = False
        self._f8_was_down = False

    def poll(self) -> None:
        if winapi.is_key_down(winapi.VK_ESCAPE):
            self.stop_requested = True
        f8_down = winapi.is_key_down(winapi.VK_F8)
        if f8_down and not self._f8_was_down:
            self.paused = not self.paused
        self._f8_was_down = f8_down

    def wait(self, seconds: float) -> bool:
        """等待 seconds 秒，期间响应 ESC/F8。返回 False 表示收到 ESC。"""
        deadline = time.perf_counter() + max(0.0, seconds)
        while True:
            self.poll()
            if self.stop_requested:
                return False
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))

    def wait_until(self, deadline: float) -> bool:
        while True:
            self.poll()
            if self.stop_requested:
                return False
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return True
            time.sleep(min(0.05, remaining))


def calculate_hold_ms(distance_px: float, client_width: int, settings: Settings) -> float:
    """根据屏幕像素距离计算鼠标按压时长。

    默认的非线性模型来自“距离越大、单位距离所需按压时间越短”的经验公式，
    比固定线性系数更适合长跳和平台居中。

    线性模型：按住时间 = 距离 × press_coefficient_ms_per_px × reference_width / 当前宽度。
    非线性模型：按住时间 = f(距离 / 棋子头部直径)，头径随窗口宽度等比换算。
    """
    if settings.jump_model == "linear":
        coeff = settings.press_coefficient_ms_per_px * settings.reference_width / max(1, client_width)
        return distance_px * coeff * settings.hold_scale

    head_diameter = settings.head_diameter_px * client_width / settings.reference_width
    head_diameter = max(1.0, head_diameter)
    scale = 0.945 * 2.0 / head_diameter
    actual_distance = distance_px * scale * (math.sqrt(6.0) / 2.0)
    press_time_ms = (
        -945.0 + math.sqrt(945.0 ** 2 + 4.0 * 105.0 * 36.0 * actual_distance)
    ) / (2.0 * 105.0) * 1000.0
    return press_time_ms * settings.hold_scale


def format_window(info: winapi.WindowInfo) -> str:
    return (
        f"hwnd=0x{info.hwnd:X} pid={info.pid} process={info.process_name or '?'} "
        f"class={info.class_name} client={info.client_width}x{info.client_height} "
        f"title={info.title!r}"
    )


def print_window_info(info: winapi.WindowInfo) -> None:
    print(f"找到游戏窗口：{info.title!r}（{info.client_width}x{info.client_height}，进程 {info.process_name}）")
    print(f"  窗口句柄=0x{info.hwnd:X}，屏幕位置=({info.client_origin[0]}, {info.client_origin[1]})")
    ratio = info.client_width / info.client_height if info.client_height else 0
    print(f"  宽高比={ratio:.3f}（标准竖屏小程序窗口约为 0.524）")


def capture_stable(
    hwnd: int,
    detector: Detector,
    hotkeys: Hotkeys,
    settings: Settings,
    timeout_s: float,
) -> tuple[Optional[np.ndarray], Optional[object], Optional[np.ndarray]]:
    """等待画面静止后返回 (原始图, Detection, 标注图)。失败时最后一张图也会返回。"""
    deadline = time.perf_counter() + timeout_s
    previous = None
    last_img = None
    last_det = None
    dark_count = 0
    while time.perf_counter() < deadline:
        hotkeys.poll()
        if hotkeys.stop_requested:
            return last_img, last_det, None
        try:
            img = winapi.capture_client(hwnd)
        except RuntimeError as exc:
            print(f"截屏失败：{exc}")
            return None, None, None
        det = detector.detect(img)
        last_img = img
        last_det = det
        if det.ok:
            dark_count = 0
            if previous is not None:
                coordinate_gaps = (
                    abs(previous.piece.x - det.piece.x),
                    abs(previous.piece.y - det.piece.y),
                    abs(previous.target.x - det.target.x),
                    abs(previous.target.y - det.target.y),
                )
                tolerance = (
                    settings.stability_tolerance_px
                    * winapi.client_geometry(hwnd)[2]
                    / settings.reference_width
                )
                if max(coordinate_gaps) <= tolerance:
                    return img, det, annotate(img, det)
            previous = det
        else:
            dark_count += 1
            previous = None
            if det.brightness < detector.min_brightness and dark_count >= 3:
                # 连续几帧都很暗，基本可以确定是结算/弹窗，不用再等满超时
                return img, det, annotate(img, det)
        if not hotkeys.wait(settings.stability_gap_s):
            return last_img, last_det, None
    if last_det is not None and last_det.ok:
        # 超时前虽然识别到了目标，但画面始终没有稳定下来，不能据此按键
        last_det.ok = False
        last_det.reason = f"画面在 {timeout_s:.1f} 秒内没有稳定下来"
    annotated = annotate(last_img, last_det) if last_img is not None and last_det is not None else None
    return last_img, last_det, annotated


def run_auto(hwnd: int, detector: Detector, settings: Settings, args: argparse.Namespace, hotkeys: Hotkeys) -> int:
    print("=" * 58)
    print(" 微信《跳一跳》自动跳跃")
    print(" ESC 随时退出；F8 暂停/继续")
    print(" 运行期间请勿移动鼠标，不要遮挡或切走游戏窗口")
    print("=" * 58)
    if settings.start_delay_s > 0:
        deadline = time.perf_counter() + settings.start_delay_s
        shown = None
        while time.perf_counter() < deadline:
            hotkeys.poll()
            if hotkeys.stop_requested:
                print("已取消。")
                return 0
            remaining = deadline - time.perf_counter()
            sec = int(math.ceil(remaining))
            if sec > 0 and sec != shown:
                shown = sec
                print(f"{sec} 秒后开始...")
            time.sleep(min(0.05, max(0.0, remaining)))
    if hotkeys.stop_requested:
        print("已取消。")
        return 0

    jump_count = 0
    attempts = 0
    paused_announced = False
    try:
        while True:
            hotkeys.poll()
            if hotkeys.stop_requested:
                break
            if hotkeys.paused:
                if not paused_announced:
                    print("已暂停。按 F8 继续，按 ESC 退出。")
                    paused_announced = True
                hotkeys.wait(0.05)
                continue
            if paused_announced:
                print("继续。")
                paused_announced = False

            # 窗口句柄可能在小程序重新加载时发生变化，使用前重新查找
            window = winapi.find_game_window(settings.window_title)
            if window is None:
                print("找不到标题匹配的《跳一跳》窗口，请确认游戏还开着。")
                break
            hwnd = window.hwnd
            if not winapi.activate_window(hwnd):
                print("无法把游戏窗口切到前台。请手动点一下游戏窗口，然后重新运行程序。")
                break
            if not winapi.is_foreground(hwnd):
                print("游戏窗口没有保持在前台，可能被其他窗口挡住了。")
                break
            hotkeys.wait(0.08)

            img, det, annotated = capture_stable(
                hwnd, detector, hotkeys, settings, settings.stability_timeout_s
            )
            if hotkeys.stop_requested:
                break
            if hotkeys.paused:
                # 识别期间用户按了 F8：回到循环顶部先暂停，不按鼠标
                continue
            if det is None or not det.ok:
                reason = det.reason if det is not None else "没有获取到游戏画面"
                print(f"停止：{reason}")
                if annotated is not None:
                    path = make_debug_path("fail")
                    save_png(path, annotated)
                    print(f"已保存失败画面：{path}")
                elif img is not None:
                    path = make_debug_path("fail_raw")
                    save_png(path, img)
                    print(f"已保存失败画面：{path}")
                if jump_count == 0:
                    print("提示：请先手动打开《跳一跳》并停在可以跳跃的游戏画面，不要停在排行榜/结算页。")
                break

            piece = det.piece
            target = det.target
            dx = target.x - piece.x
            dy = target.y - piece.y
            distance = (dx * dx + dy * dy) ** 0.5
            width = winapi.client_geometry(hwnd)[2]
            hold_ms = calculate_hold_ms(distance, width, settings)
            if not (settings.min_hold_ms <= hold_ms <= settings.max_hold_ms):
                print(
                    f"停止：本次识别结果需要按压 {hold_ms:.0f}ms，超出了安全范围 "
                    f"{settings.min_hold_ms:.0f}~{settings.max_hold_ms:.0f}ms。"
                )
                print("可能识别到了错误目标，或窗口大小发生了变化。")
                path = make_debug_path("bad_target")
                save_png(path, annotate(img, det, hold_ms))
                raw_path = make_debug_path("bad_target_raw")
                save_png(raw_path, img)
                print(f"已保存识别画面：{path}")
                break

            jump_count += 1
            attempts = jump_count
            method_text = "轮廓" if target.method == "geometry" else "颜色"
            print(
                f"第 {jump_count} 跳：棋子({piece.x:.1f}, {piece.y:.1f}) -> "
                f"目标({target.x:.1f}, {target.y:.1f})[{method_text}]，"
                f"距离 {distance:.1f}px，按压 {hold_ms:.0f}ms（窗口宽 {width}px）"
            )
            if settings.debug or args.debug:
                path = make_debug_path(f"step{jump_count:03d}")
                save_png(path, annotate(img, det, hold_ms))
                raw_path = make_debug_path(f"step{jump_count:03d}_raw")
                save_png(raw_path, img)

            x0, y0, cw, ch = winapi.client_geometry(hwnd)
            press_x = int(round(x0 + cw * settings.press_x_ratio))
            press_y = int(round(y0 + ch * settings.press_y_ratio))
            actual_s, aborted = winapi.hold_mouse(
                hwnd,
                press_x,
                press_y,
                hold_ms / 1000.0,
                abort=lambda: (hotkeys.poll(), hotkeys.stop_requested)[1],
            )
            if aborted:
                print(f"已中止（实际按住 {actual_s * 1000:.0f}ms）。")
                break
            # 松手后留出落地和镜头稳定的时间
            if not hotkeys.wait(settings.landing_wait_s):
                break

            if args.steps and jump_count >= args.steps:
                print(f"已执行指定的 {args.steps} 跳。")
                break
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，已停止。")
    except RuntimeError as exc:
        print(f"发生错误：{exc}")
        if args.debug:
            traceback.print_exc()
        return 1
    finally:
        try:
            # 万一异常发生在按住鼠标期间，确保左键松开
            winapi.mouse_up()
        except Exception:
            pass

    print(f"程序结束，本次共执行了 {attempts} 次跳跃。")
    try:
        winapi.mouse_up()
    except Exception:
        pass
    return 0


def run_preview(hwnd: int, detector: Detector, settings: Settings) -> int:
    if not winapi.activate_window(hwnd):
        print("无法将游戏窗口切到前台。")
        return 1
    time.sleep(0.1)
    try:
        img = winapi.capture_client(hwnd)
    except RuntimeError as exc:
        print(f"截屏失败：{exc}")
        return 1
    det = detector.detect(img)
    annotated = annotate(img, det)
    path = make_debug_path("preview")
    save_png(path, annotated)
    if det.ok:
        dx = det.target.x - det.piece.x
        dy = det.target.y - det.piece.y
        distance = (dx * dx + dy * dy) ** 0.5
        width = winapi.client_geometry(hwnd)[2]
        hold_ms = calculate_hold_ms(distance, width, settings)
        print("识别成功。")
        print(f"  棋子底部中心：({det.piece.x:.1f}, {det.piece.y:.1f})")
        method_text = "轮廓几何" if det.target.method == "geometry" else "颜色顶面"
        tolerance_text = f"，颜色容差={det.target.tolerance}" if det.target.tolerance else ""
        print(
            f"  目标顶面中心：({det.target.x:.1f}, {det.target.y:.1f})，"
            f"定位方式={method_text}{tolerance_text}"
        )
        if det.target.color_center is not None and det.target.geom_center is not None:
            print(
                f"  参考中心：颜色=({det.target.color_center[0]:.1f}, {det.target.color_center[1]:.1f})，"
                f"轮廓=({det.target.geom_center[0]:.1f}, {det.target.geom_center[1]:.1f})"
            )
        print(f"  距离={distance:.1f}px，按当前模型需按压 {hold_ms:.0f}ms")
    else:
        print(f"识别失败：{det.reason}")
    print(f"预览图已保存：{path}")
    return 0 if det.ok else 1


def list_windows() -> None:
    all_windows = winapi.list_windows(include_empty_titles=False)
    windows = [
        w
        for w in all_windows
        if w.visible and w.client_width >= 100 and w.client_height >= 80
    ]
    print("有标题的可见窗口（只列出客户区足够大的顶层窗口）：")
    for w in sorted(windows, key=lambda it: (it.process_name.lower(), it.title)):
        state = "最小化" if w.iconic else "可见"
        print(f"[{state}] {format_window(w)}")
    game = winapi.find_game_window("跳一跳")
    if game is not None:
        print(f"\n看起来像《跳一跳》的窗口：{format_window(game)}")
    else:
        print("\n没有找到标题包含“跳一跳”的微信小程序窗口。")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    winapi.enable_dpi_awareness()

    if args.list_windows:
        list_windows()
        return 0

    try:
        settings = load_settings(args.config)
    except RuntimeError as exc:
        print(exc)
        return 1
    if args.window_title is not None:
        settings.window_title = args.window_title.strip() or settings.window_title
    if args.model is not None:
        settings.jump_model = args.model
    if args.scale is not None:
        settings.hold_scale = args.scale
    if args.coefficient is not None:
        if settings.jump_model != "linear":
            print("提示：--coefficient 只用于线性模型；当前是非线性模型，请改用 --scale 微调中心。")
        settings.press_coefficient_ms_per_px = args.coefficient
    if args.delay is not None:
        settings.start_delay_s = args.delay
    if args.debug:
        settings.debug = True
    try:
        settings.validate()
    except ValueError as exc:
        print(f"参数错误：{exc}")
        return 1

    if sys.platform != "win32":
        print("本程序只支持 Windows。")
        return 1
    if args.steps < 0:
        print("--steps 不能小于 0。")
        return 1

    window = winapi.find_game_window(settings.window_title)
    if window is None:
        print(f"没有找到标题包含“{settings.window_title}”的微信小程序窗口。")
        print("请先在电脑版微信中打开《跳一跳》，并停在游戏画面中，然后重新运行。")
        print("如果不确定窗口标题，可运行：python auto_jump.py --list-windows")
        return 2
    print_window_info(window)
    if args.preview:
        detector = Detector(settings.color_tolerance, settings.min_game_brightness)
        return run_preview(window.hwnd, detector, settings)

    print(
        f"识别参数：颜色容差={settings.color_tolerance}，最低亮度={settings.min_game_brightness}，"
        f"按压模型={settings.jump_model}，微调系数={settings.hold_scale:.3f}"
    )
    if abs(window.client_width - settings.reference_width) > 2:
        print(
            f"注意：当前游戏窗口宽 {window.client_width}px，与标定的 {settings.reference_width}px 不同，"
            "程序会按窗口宽度换算按压模型；如果落点不准，请保持窗口大小固定后重新运行预览。"
        )
    detector = Detector(settings.color_tolerance, settings.min_game_brightness)
    hotkeys = Hotkeys()
    winapi.begin_high_resolution_timers()
    try:
        return run_auto(window.hwnd, detector, settings, args, hotkeys)
    except KeyboardInterrupt:
        print("\n已停止。")
        return 0
    except Exception as exc:  # 最后一道保护，不让用户的游戏停在按住状态
        print(f"发生未预期的错误：{exc}")
        if settings.debug or args.debug:
            traceback.print_exc()
        return 1
    finally:
        try:
            winapi.mouse_up()
        except Exception:
            pass
        winapi.end_high_resolution_timers()


if __name__ == "__main__":
    raise SystemExit(main())
