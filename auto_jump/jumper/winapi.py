"""Windows 窗口、截屏、鼠标、键盘与高精度计时封装（仅使用 Python 标准库 + Pillow）。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import ImageGrab

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
winmm = ctypes.WinDLL("winmm", use_last_error=True)

try:
    shcore = ctypes.WinDLL("shcore", use_last_error=True)
except OSError:
    shcore = None

EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

# 鼠标事件
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
INPUT_MOUSE = 0
KEYEVENTF_KEYUP = 0x0002

# 虚拟键码
VK_ESCAPE = 0x1B
VK_F8 = 0x77
VK_MENU = 0x12

# GetSystemMetrics
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SM_CXSCREEN = 0
SM_CYSCREEN = 1

WECHAT_PROCESS_NAMES = {
    "wechatappex.exe",
    "wechat.exe",
    "weixin.exe",
}

# ---- ctypes 函数签名 ----
user32.EnumWindows.argtypes = [ctypes.c_void_p, wt.LPARAM]
user32.EnumWindows.restype = wt.BOOL
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.IsWindowVisible.restype = wt.BOOL
user32.IsWindow.argtypes = [wt.HWND]
user32.IsWindow.restype = wt.BOOL
user32.IsIconic.argtypes = [wt.HWND]
user32.IsIconic.restype = wt.BOOL
user32.GetWindowTextLengthW.argtypes = [wt.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.GetClassNameW.restype = ctypes.c_int
user32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetWindowRect.restype = wt.BOOL
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.GetClientRect.restype = wt.BOOL
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
user32.ClientToScreen.restype = wt.BOOL
user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
user32.GetWindowThreadProcessId.restype = wt.DWORD
user32.GetForegroundWindow.restype = wt.HWND
user32.SetForegroundWindow.argtypes = [wt.HWND]
user32.SetForegroundWindow.restype = wt.BOOL
user32.BringWindowToTop.argtypes = [wt.HWND]
user32.BringWindowToTop.restype = wt.BOOL
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.ShowWindow.restype = wt.BOOL
user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
user32.AttachThreadInput.restype = wt.BOOL
user32.SetFocus.argtypes = [wt.HWND]
user32.SetFocus.restype = wt.HWND
user32.SwitchToThisWindow.argtypes = [wt.HWND, wt.BOOL]
user32.SwitchToThisWindow.restype = ctypes.c_void_p
user32.keybd_event.argtypes = [wt.BYTE, wt.BYTE, wt.DWORD, ctypes.POINTER(ctypes.c_ulong)]
user32.keybd_event.restype = None
user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
user32.SetCursorPos.restype = wt.BOOL
user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
user32.GetCursorPos.restype = wt.BOOL
user32.mouse_event.argtypes = [wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_void_p]
user32.mouse_event.restype = None
user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
user32.GetAsyncKeyState.restype = ctypes.c_short
user32.WindowFromPoint.argtypes = [wt.POINT]
user32.WindowFromPoint.restype = wt.HWND
user32.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
user32.GetAncestor.restype = wt.HWND
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int

try:
    user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    user32.SetProcessDpiAwarenessContext.restype = wt.BOOL
except AttributeError:
    pass

kernel32.GetCurrentThreadId.argtypes = []
kernel32.GetCurrentThreadId.restype = wt.DWORD
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.CloseHandle.restype = wt.BOOL
kernel32.QueryFullProcessImageNameW.argtypes = [
    wt.HANDLE,
    wt.DWORD,
    wt.LPWSTR,
    ctypes.POINTER(wt.DWORD),
]
kernel32.QueryFullProcessImageNameW.restype = wt.BOOL

if shcore is not None:
    shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
    shcore.SetProcessDpiAwareness.restype = ctypes.c_long

winmm.timeBeginPeriod.argtypes = [ctypes.c_uint]
winmm.timeBeginPeriod.restype = ctypes.c_uint
winmm.timeEndPeriod.argtypes = [ctypes.c_uint]
winmm.timeEndPeriod.restype = ctypes.c_uint


# ---- 基础工具 ----
def enable_dpi_awareness() -> None:
    """让坐标、截屏和鼠标位置都使用物理像素，避免系统缩放导致偏移。"""
    try:
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        if shcore is not None and shcore.SetProcessDpiAwareness(2) == 0:
            return
    except (AttributeError, OSError):
        pass
    try:
        user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def begin_high_resolution_timers() -> None:
    """把 Windows 定时器精度临时提高到 1ms，让长按时长更准。"""
    try:
        winmm.timeBeginPeriod(1)
    except Exception:
        pass


def end_high_resolution_timers() -> None:
    try:
        winmm.timeEndPeriod(1)
    except Exception:
        pass


def sleep_until(deadline: float, abort: Optional[Callable[[], bool]] = None) -> bool:
    """睡到 perf_counter() 的指定时刻。返回 False 表示被 abort 中断。"""
    while True:
        if abort is not None and abort():
            return False
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return True
        if remaining > 0.0015:
            # 分小段睡，既保证精度也保证热键响应
            time.sleep(min(remaining - 0.001, 0.02))
        else:
            # 最后 1~2ms 忙等
            pass


def sleep_interruptible(
    seconds: float, abort: Optional[Callable[[], bool]] = None, step: float = 0.05
) -> bool:
    """可被 abort 打断的普通等待。返回 False 表示被中断。"""
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        if abort is not None and abort():
            return False
        time.sleep(min(step, max(0.0, deadline - time.perf_counter())))
    return True


# ---- 窗口 ----
@dataclass
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    pid: int
    process_name: str
    rect: tuple[int, int, int, int]
    client_origin: tuple[int, int]
    client_size: tuple[int, int]
    visible: bool
    iconic: bool

    @property
    def client_width(self) -> int:
        return self.client_size[0]

    @property
    def client_height(self) -> int:
        return self.client_size[1]


def get_process_name(pid: int) -> str:
    handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name
    finally:
        kernel32.CloseHandle(handle)
    return ""


def client_geometry(hwnd: int) -> tuple[int, int, int, int]:
    """返回客户区左上角屏幕坐标与宽高：(x, y, w, h)。"""
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("无法读取游戏窗口大小")
    origin = wt.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise RuntimeError("无法读取游戏窗口位置")
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        raise RuntimeError("游戏窗口当前没有可见区域")
    return origin.x, origin.y, w, h


def _window_info(hwnd: int, visible: bool, iconic: bool) -> WindowInfo:
    length = user32.GetWindowTextLengthW(hwnd)
    title_buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title_buf, length + 1)
    class_buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, class_buf, 256)
    pid = wt.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    rect = wt.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    try:
        ox, oy, cw, ch = client_geometry(hwnd)
    except RuntimeError:
        ox, oy, cw, ch = 0, 0, 0, 0
    return WindowInfo(
        hwnd=int(hwnd),
        title=title_buf.value,
        class_name=class_buf.value,
        pid=int(pid.value),
        process_name=get_process_name(pid.value),
        rect=(rect.left, rect.top, rect.right, rect.bottom),
        client_origin=(ox, oy),
        client_size=(cw, ch),
        visible=visible,
        iconic=iconic,
    )


def list_windows(include_empty_titles: bool = False) -> list[WindowInfo]:
    result: list[WindowInfo] = []

    def callback(hwnd, lparam):
        visible = bool(user32.IsWindowVisible(hwnd))
        iconic = bool(user32.IsIconic(hwnd))
        info = _window_info(hwnd, visible, iconic)
        if not include_empty_titles and not info.title:
            return True
        result.append(info)
        return True

    user32.EnumWindows(ctypes.cast(EnumWindowsProc(callback), ctypes.c_void_p), 0)
    return result


def find_game_window(title_keyword: str = "跳一跳") -> Optional[WindowInfo]:
    """找到微信《跳一跳》的小程序窗口。优先按微信进程名和标题匹配。"""
    windows = list_windows(include_empty_titles=False)

    def matches(w: WindowInfo) -> bool:
        return title_keyword in w.title and "DeepSeek" not in w.title

    wechat = [
        w
        for w in windows
        if matches(w)
        and w.process_name.lower() in WECHAT_PROCESS_NAMES
        and w.client_width > 50
        and w.client_height > 50
    ]
    if wechat:
        # 标题完全一致、非最小化、接近竖屏游戏比例的优先
        wechat.sort(
            key=lambda w: (
                w.title != title_keyword,
                w.iconic,
                abs((w.client_width / max(1, w.client_height)) - 0.52),
            )
        )
        return wechat[0]

    # 兼容少数非标准微信进程名的版本：仅接受竖屏小程序窗口，排除浏览器/IDE
    for w in windows:
        if not matches(w) or w.client_width <= 50 or w.client_height <= 50:
            continue
        aspect = w.client_width / w.client_height
        if 0.35 <= aspect <= 0.9 and w.class_name.startswith("Chrome_WidgetWin"):
            if w.process_name.lower() not in {
                "chrome.exe",
                "msedge.exe",
                "firefox.exe",
                "node.exe",
                "python.exe",
                "pythonw.exe",
            }:
                return w
    return None


def activate_window(hwnd: int) -> bool:
    """把游戏窗口恢复到前台。返回是否成功。"""
    if not user32.IsWindow(hwnd):
        return False
    if not user32.IsWindowVisible(hwnd):
        user32.ShowWindow(hwnd, 5)  # SW_SHOW
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    if user32.GetForegroundWindow() == hwnd:
        return True

    my_tid = kernel32.GetCurrentThreadId()
    target_pid = wt.DWORD(0)
    target_tid = user32.GetWindowThreadProcessId(hwnd, ctypes.byref(target_pid))
    fg = user32.GetForegroundWindow()
    fg_pid = wt.DWORD(0)
    fg_tid = user32.GetWindowThreadProcessId(fg, ctypes.byref(fg_pid)) if fg else 0
    attached: list[int] = []
    try:
        for tid in {fg_tid, target_tid}:
            if tid and tid != my_tid:
                if user32.AttachThreadInput(my_tid, tid, True):
                    attached.append(tid)
        user32.BringWindowToTop(hwnd)
        user32.ShowWindow(hwnd, 5)
        user32.SetForegroundWindow(hwnd)
        user32.SetFocus(hwnd)
    finally:
        for tid in attached:
            user32.AttachThreadInput(my_tid, tid, False)

    time.sleep(0.08)
    if user32.GetForegroundWindow() == hwnd:
        return True

    # 有些情况下 Windows 的前台锁会拒绝切换，模拟一次 Alt 键通常可以解除
    user32.keybd_event(VK_MENU, 0, 0, None)
    user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, None)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.08)
    if user32.GetForegroundWindow() == hwnd:
        return True

    user32.SwitchToThisWindow(hwnd, True)
    time.sleep(0.08)
    return user32.GetForegroundWindow() == hwnd


def root_window_at(x: int, y: int) -> int:
    hwnd = user32.WindowFromPoint(wt.POINT(int(x), int(y)))
    if not hwnd:
        return 0
    root = user32.GetAncestor(hwnd, 2)  # GA_ROOT
    return int(root or hwnd)


def is_foreground(hwnd: int) -> bool:
    return user32.GetForegroundWindow() == hwnd


def capture_client(hwnd: int) -> np.ndarray:
    """截取窗口客户区，返回 BGR 格式的 numpy 数组。必须先把游戏窗口放在前台。"""
    if not user32.IsWindow(hwnd):
        raise RuntimeError("游戏窗口已关闭")
    if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        raise RuntimeError("游戏窗口已最小化或被隐藏")
    x, y, w, h = client_geometry(hwnd)
    sx, sy = user32.GetSystemMetrics(SM_XVIRTUALSCREEN), user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    sw, sh = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN), user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    if x < sx or y < sy or x + w > sx + sw or y + h > sy + sh:
        raise RuntimeError("游戏窗口超出了屏幕可见范围，请把它移到屏幕内")
    shot = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
    rgb = np.asarray(shot.convert("RGB"), dtype=np.uint8)
    if rgb.shape[0] != h or rgb.shape[1] != w:
        raise RuntimeError("截屏尺寸与游戏窗口不一致，可能被遮挡或窗口正在变化")
    return rgb[:, :, ::-1].copy()


# ---- 鼠标、键盘 ----
def get_cursor_pos() -> tuple[int, int]:
    point = wt.POINT(0, 0)
    user32.GetCursorPos(ctypes.byref(point))
    return int(point.x), int(point.y)


def move_cursor(x: int, y: int) -> bool:
    if not user32.SetCursorPos(int(x), int(y)):
        return False
    time.sleep(0.02)
    cx, cy = get_cursor_pos()
    return abs(cx - int(x)) <= 2 and abs(cy - int(y)) <= 2


def mouse_down() -> None:
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, None)


def mouse_up() -> None:
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, None)


def is_key_down(vk: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def hold_mouse(
    hwnd: int,
    screen_x: int,
    screen_y: int,
    duration_s: float,
    abort: Optional[Callable[[], bool]] = None,
) -> tuple[float, bool]:
    """在屏幕坐标按下鼠标左键并保持 duration_s 秒。

    返回 (实际按住时长, 是否被 abort 中断)。无论发生什么都会松开左键。
    """
    if not move_cursor(screen_x, screen_y):
        raise RuntimeError("鼠标无法移动：可能被沙箱或其他程序拦截")
    if not is_foreground(hwnd):
        raise RuntimeError("游戏窗口不在前台，无法向它发送鼠标输入")
    over = root_window_at(screen_x, screen_y)
    if over != hwnd:
        raise RuntimeError("鼠标位置被其他窗口遮挡，无法按下游戏画面")

    t0 = time.perf_counter()
    aborted = False
    mouse_down()
    try:
        if not sleep_until(t0 + duration_s, abort):
            aborted = True
    finally:
        mouse_up()
    actual = time.perf_counter() - t0
    return actual, aborted
