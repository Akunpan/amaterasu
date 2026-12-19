# -*- coding: utf-8 -*-
"""AMATERASU Zero-Dependency Windows Desktop Controller (Win32 ctypes: pointer, click, Unicode type, hotkey, windows, PNG screenshot)."""
from __future__ import annotations

import ctypes
import os
import struct
import time
import zlib
from ctypes import wintypes
from pathlib import Path
from typing import Any

_IS_WIN = (os.name == "nt")

_VK_MAP: dict[str, int] = {
    "backspace": 0x08, "bs": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D,
    "shift": 0x10, "ctrl": 0x11, "control": 0x11, "alt": 0x12, "menu": 0x12,
    "pause": 0x13, "capslock": 0x14, "esc": 0x1B, "escape": 0x1B, "space": 0x20,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22, "end": 0x23, "home": 0x24,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, "printscreen": 0x2C,
    "insert": 0x2D, "ins": 0x2D, "delete": 0x2E, "del": 0x2E,
    "win": 0x5B, "lwin": 0x5B, "super": 0x5B, "rwin": 0x5C,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
    **{str(i): 0x30 + i for i in range(10)},
    **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
}

if _IS_WIN:
    _ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", _ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD), ("dwExtraInfo", _ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]

    class _INPUTUNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def encode_png_rgb(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Pure stdlib PNG encoder (RGB24) — zero Pillow/PIL dependency."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        off = y * stride
        raw.extend(rgb_bytes[off : off + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")


def parse_hotkey(keys: str | list[str]) -> list[str]:
    if isinstance(keys, str):
        parts = [k.strip().lower() for k in keys.replace("-", "+").split("+") if k.strip()]
    elif isinstance(keys, list):
        parts = [str(k).strip().lower() for k in keys if str(k).strip()]
    else:
        parts = []
    return parts


class DesktopController:
    """Lightweight Windows desktop automation with top-left (0,0) failsafe & dry-run support."""

    def __init__(self, dry_run: bool = False, failsafe: bool = True) -> None:
        self.dry_run = bool(dry_run)
        self.failsafe = bool(failsafe)
        self._dpi_init = False
        self._dry_pos = [640, 360]
        self._dry_clipboard = ""
        self._dry_log: list[dict[str, Any]] = []

    def _ensure_win(self) -> tuple[Any, Any]:
        if not _IS_WIN:
            raise RuntimeError("DesktopController requires Windows")
        u32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        if not self._dpi_init:
            try:
                u32.SetProcessDPIAware()
            except Exception:
                pass
            self._dpi_init = True
        return u32, gdi32

    def _get_cursor(self) -> tuple[int, int]:
        if self.dry_run:
            return self._dry_pos[0], self._dry_pos[1]
        u32, _ = self._ensure_win()
        pt = wintypes.POINT()
        u32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _check_failsafe(self) -> None:
        if not self.failsafe:
            return
        x, y = self._get_cursor()
        if x <= 2 and y <= 2:
            raise RuntimeError("Failsafe triggered: cursor is at top-left corner (0,0)")

    def _screen_size(self) -> tuple[int, int]:
        if self.dry_run:
            return 1920, 1080
        u32, _ = self._ensure_win()
        return int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))

    def _send_inputs(self, inputs: list[Any]) -> None:
        if self.dry_run or not inputs:
            return
        u32, _ = self._ensure_win()
        arr = (_INPUT * len(inputs))(*inputs)
        u32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(_INPUT))

    def get_state(self, max_windows: int = 20) -> dict[str, Any]:
        w, h = self._screen_size()
        cx, cy = self._get_cursor()
        if self.dry_run:
            return {
                "ok": True, "dry_run": True, "screen": {"width": w, "height": h},
                "cursor": {"x": cx, "y": cy}, "active_window": "DryRunWindow",
                "windows": [{"title": "DryRunWindow", "x": 100, "y": 100, "w": 800, "h": 600}],
            }
        u32, _ = self._ensure_win()
        fg = u32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(256)
        u32.GetWindowTextW(fg, buf, 256)
        active_title = buf.value.strip()

        wins: list[dict[str, Any]] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd: int, _lp: int) -> bool:
            if not u32.IsWindowVisible(hwnd):
                return True
            tlen = u32.GetWindowTextLengthW(hwnd)
            if tlen <= 0:
                return True
            tb = ctypes.create_unicode_buffer(min(256, tlen + 1))
            u32.GetWindowTextW(hwnd, tb, len(tb))
            title = tb.value.strip()
            if not title:
                return True
            rc = wintypes.RECT()
            u32.GetWindowRect(hwnd, ctypes.byref(rc))
            ww, wh = int(rc.right - rc.left), int(rc.bottom - rc.top)
            if ww >= 40 and wh >= 30:
                wins.append({"title": title[:120], "x": int(rc.left), "y": int(rc.top), "w": ww, "h": wh, "active": (hwnd == fg)})
            return len(wins) < max_windows

        u32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        return {
            "ok": True,
            "screen": {"width": w, "height": h},
            "cursor": {"x": cx, "y": cy},
            "active_window": active_title,
            "windows": wins,
        }

    def move(self, x: int, y: int, smooth: bool = True, duration_ms: int = 120) -> dict[str, Any]:
        self._check_failsafe()
        sw, sh = self._screen_size()
        tx = max(0, min(sw - 1, int(x)))
        ty = max(0, min(sh - 1, int(y)))
        if self.dry_run:
            self._dry_pos = [tx, ty]
            self._dry_log.append({"action": "move", "x": tx, "y": ty, "smooth": smooth})
            return {"ok": True, "dry_run": True, "x": tx, "y": ty}
        u32, _ = self._ensure_win()
        if smooth and duration_ms > 0:
            sx, sy = self._get_cursor()
            steps = max(4, min(24, duration_ms // 10))
            dt = (duration_ms / 1000.0) / steps
            for i in range(1, steps + 1):
                self._check_failsafe()
                t = i / steps
                ease = t * t * (3.0 - 2.0 * t)
                u32.SetCursorPos(int(round(sx + (tx - sx) * ease)), int(round(sy + (ty - sy) * ease)))
                time.sleep(dt)
        else:
            u32.SetCursorPos(tx, ty)
        return {"ok": True, "x": tx, "y": ty}

    def click(self, x: int | None = None, y: int | None = None, button: str = "left", clicks: int = 1, smooth: bool = True) -> dict[str, Any]:
        self._check_failsafe()
        if x is not None and y is not None:
            self.move(int(x), int(y), smooth=smooth)
        cx, cy = self._get_cursor()
        btn = str(button or "left").strip().lower()
        n_clicks = max(1, min(3, int(clicks or 1)))
        if self.dry_run:
            self._dry_log.append({"action": "click", "x": cx, "y": cy, "button": btn, "clicks": n_clicks})
            return {"ok": True, "dry_run": True, "x": cx, "y": cy, "button": btn, "clicks": n_clicks}
        flags = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}.get(btn)
        if flags is None:
            return {"ok": False, "error": f"Unknown mouse button: {button}"}
        dn, up = flags
        for i in range(n_clicks):
            self._check_failsafe()
            self._send_inputs([
                _INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(dwFlags=dn))),
                _INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(dwFlags=up))),
            ])
            if i + 1 < n_clicks:
                time.sleep(0.05)
        return {"ok": True, "x": cx, "y": cy, "button": btn, "clicks": n_clicks}

    def scroll(self, delta: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
        self._check_failsafe()
        if x is not None and y is not None:
            self.move(int(x), int(y), smooth=False)
        cx, cy = self._get_cursor()
        d = int(delta)
        if self.dry_run:
            self._dry_log.append({"action": "scroll", "delta": d, "x": cx, "y": cy})
            return {"ok": True, "dry_run": True, "delta": d, "x": cx, "y": cy}
        wheel = ctypes.c_uint32(d * 120).value
        self._send_inputs([_INPUT(type=0, u=_INPUTUNION(mi=_MOUSEINPUT(mouseData=wheel, dwFlags=0x0800)))])
        return {"ok": True, "delta": d, "x": cx, "y": cy}

    def type_text(self, text: str, enter: bool = False) -> dict[str, Any]:
        self._check_failsafe()
        s = str(text or "")
        if self.dry_run:
            self._dry_log.append({"action": "type", "text": s, "enter": bool(enter)})
            return {"ok": True, "dry_run": True, "chars": len(s), "enter": bool(enter)}
        inputs: list[Any] = []
        for ch in s:
            if ch == "\n":
                inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0x0D, dwFlags=0))))
                inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0x0D, dwFlags=0x0002))))
            else:
                code = ord(ch)
                inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0, wScan=code, dwFlags=0x0004))))
                inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0, wScan=code, dwFlags=0x0004 | 0x0002))))
        if enter:
            inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0x0D, dwFlags=0))))
            inputs.append(_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=0x0D, dwFlags=0x0002))))
        self._send_inputs(inputs)
        return {"ok": True, "chars": len(s), "enter": bool(enter)}

    def hotkey(self, keys: str | list[str]) -> dict[str, Any]:
        self._check_failsafe()
        parts = parse_hotkey(keys)
        if not parts:
            return {"ok": False, "error": "keys are required"}
        vks: list[int] = []
        for k in parts:
            vk = _VK_MAP.get(k)
            if vk is None:
                return {"ok": False, "error": f"Unknown key: {k}"}
            vks.append(vk)
        if self.dry_run:
            self._dry_log.append({"action": "hotkey", "keys": parts})
            return {"ok": True, "dry_run": True, "keys": parts}
        inputs = [_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=vk, dwFlags=0))) for vk in vks]
        inputs += [_INPUT(type=1, u=_INPUTUNION(ki=_KEYBDINPUT(wVk=vk, dwFlags=0x0002))) for vk in reversed(vks)]
        self._send_inputs(inputs)
        return {"ok": True, "keys": parts}

    def focus_window(self, title_query: str) -> dict[str, Any]:
        self._check_failsafe()
        q = str(title_query or "").strip().lower()
        if not q:
            return {"ok": False, "error": "title is required"}
        if self.dry_run:
            self._dry_log.append({"action": "focus", "title": title_query})
            return {"ok": True, "dry_run": True, "matched": title_query}
        u32, _ = self._ensure_win()
        matched: dict[str, Any] = {}
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            if not u32.IsWindowVisible(hwnd):
                return True
            tlen = u32.GetWindowTextLengthW(hwnd)
            if tlen <= 0:
                return True
            tb = ctypes.create_unicode_buffer(min(256, tlen + 1))
            u32.GetWindowTextW(hwnd, tb, len(tb))
            t = tb.value.strip()
            if q in t.lower():
                matched["hwnd"] = hwnd
                matched["title"] = t
                return False
            return True

        u32.EnumWindows(WNDENUMPROC(_cb), 0)
        if not matched:
            return {"ok": False, "error": f"No visible window matching: {title_query}"}
        u32.ShowWindow(matched["hwnd"], 9)  # SW_RESTORE
        u32.SetForegroundWindow(matched["hwnd"])
        return {"ok": True, "matched": matched["title"]}

    def clipboard_get(self, max_chars: int = 16000) -> dict[str, Any]:
        if self.dry_run:
            return {"ok": True, "dry_run": True, "text": self._dry_clipboard[:max_chars], "chars": len(self._dry_clipboard)}
        u32, _ = self._ensure_win()
        k32 = ctypes.windll.kernel32
        k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        u32.GetClipboardData.restype = wintypes.HGLOBAL
        if not u32.OpenClipboard(0):
            return {"ok": False, "error": "Failed to open clipboard"}
        try:
            h = u32.GetClipboardData(13)  # CF_UNICODETEXT
            if not h:
                return {"ok": True, "text": "", "chars": 0}
            ptr = k32.GlobalLock(h)
            if not ptr:
                return {"ok": True, "text": "", "chars": 0}
            try:
                txt = ctypes.wstring_at(ptr)
            finally:
                k32.GlobalUnlock(h)
            return {"ok": True, "text": txt[:max_chars], "chars": len(txt), "truncated": len(txt) > max_chars}
        finally:
            u32.CloseClipboard()

    def clipboard_set(self, text: str) -> dict[str, Any]:
        s = str(text or "")
        if self.dry_run:
            self._dry_clipboard = s
            self._dry_log.append({"action": "clipboard_set", "chars": len(s)})
            return {"ok": True, "dry_run": True, "chars": len(s)}
        u32, _ = self._ensure_win()
        k32 = ctypes.windll.kernel32
        k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        k32.GlobalAlloc.restype = wintypes.HGLOBAL
        k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        k32.GlobalLock.restype = ctypes.c_void_p
        k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        u32.SetClipboardData.restype = wintypes.HANDLE
        data = (s + "\x00").encode("utf-16-le")
        if not u32.OpenClipboard(0):
            return {"ok": False, "error": "Failed to open clipboard"}
        try:
            u32.EmptyClipboard()
            h = k32.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
            if not h:
                return {"ok": False, "error": "GlobalAlloc failed"}
            ptr = k32.GlobalLock(h)
            if not ptr:
                return {"ok": False, "error": "GlobalLock failed"}
            try:
                ctypes.memmove(ptr, data, len(data))
            finally:
                k32.GlobalUnlock(h)
            if not u32.SetClipboardData(13, h):
                return {"ok": False, "error": "SetClipboardData failed"}
            return {"ok": True, "chars": len(s)}
        finally:
            u32.CloseClipboard()

    def screenshot_bytes(self, region: list[int] | None = None) -> tuple[bytes, int, int]:
        if self.dry_run:
            w, h = (int(region[2]), int(region[3])) if (region and len(region) == 4) else (4, 4)
            w, h = max(1, w), max(1, h)
            return encode_png_rgb(w, h, bytes(w * h * 3)), w, h
        u32, gdi32 = self._ensure_win()
        sw, sh = self._screen_size()
        if region and len(region) == 4:
            rx, ry, rw, rh = max(0, int(region[0])), max(0, int(region[1])), max(1, int(region[2])), max(1, int(region[3]))
            rw, rh = min(rw, sw - rx), min(rh, sh - ry)
        else:
            rx, ry, rw, rh = 0, 0, sw, sh

        hdc_scr = u32.GetDC(0)
        hdc_mem = gdi32.CreateCompatibleDC(hdc_scr)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_scr, rw, rh)
        old = gdi32.SelectObject(hdc_mem, hbmp)
        try:
            gdi32.BitBlt(hdc_mem, 0, 0, rw, rh, hdc_scr, rx, ry, 0x00CC0020)
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = rw
            bmi.bmiHeader.biHeight = -rh
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 24
            bmi.bmiHeader.biCompression = 0
            row_stride = ((rw * 3 + 3) // 4) * 4
            buf = ctypes.create_string_buffer(row_stride * rh)
            gdi32.GetDIBits(hdc_mem, hbmp, 0, rh, buf, ctypes.byref(bmi), 0)
            raw = buf.raw
            rgb = bytearray(rw * rh * 3)
            for y in range(rh):
                src_off, dst_off = y * row_stride, y * rw * 3
                row = raw[src_off : src_off + rw * 3]
                rgb[dst_off : dst_off + rw * 3 : 3] = row[2::3]
                rgb[dst_off + 1 : dst_off + rw * 3 : 3] = row[1::3]
                rgb[dst_off + 2 : dst_off + rw * 3 : 3] = row[0::3]
            return encode_png_rgb(rw, rh, bytes(rgb)), rw, rh
        finally:
            gdi32.SelectObject(hdc_mem, old)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            u32.ReleaseDC(0, hdc_scr)

    def screenshot(self, out_path: Path, region: list[int] | None = None) -> dict[str, Any]:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        png, w, h = self.screenshot_bytes(region=region)
        out_path.write_bytes(png)
        res: dict[str, Any] = {"ok": True, "path": str(out_path), "width": w, "height": h, "bytes": len(png)}
        if self.dry_run:
            res["dry_run"] = True
        return res
