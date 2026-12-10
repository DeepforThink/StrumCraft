from __future__ import annotations

import json
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
HELPER_BIN = ROOT_DIR / "native" / "bin" / "sc_audio_capture"


def is_desktop_capture_available() -> bool:
    return sys.platform == "darwin" and HELPER_BIN.exists()


def list_running_audio_apps() -> List[Dict[str, Any]]:
    """Return currently running macOS GUI applications, prioritizing music apps."""
    if not is_desktop_capture_available():
        return []
    proc = subprocess.run(
        [str(HELPER_BIN), "--list-apps"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        apps = json.loads(proc.stdout)
        if isinstance(apps, list):
            return apps
    except Exception:
        pass
    return []


@dataclass
class ActiveCapture:
    session_id: str
    bundle_id: str
    app_name: str
    output_wav: Path
    process: subprocess.Popen[str]
    started_at: float
    seconds: float = 0.0
    level: float = 0.0
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    stopped: bool = False


class DesktopCaptureManager:
    """Thread-safe controller for macOS ScreenCaptureKit desktop audio recording."""

    def __init__(self, captures_dir: Path) -> None:
        self.captures_dir = captures_dir
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._current: Optional[ActiveCapture] = None

    def _read_stdout(self, cap: ActiveCapture) -> None:
        assert cap.process.stdout is not None
        for line in cap.process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            with self._lock:
                if "seconds" in msg:
                    cap.seconds = float(msg["seconds"])
                if "level" in msg:
                    cap.level = float(msg["level"])
                if "error" in msg:
                    cap.error_code = str(msg["error"])
                    cap.error_message = str(msg.get("message") or msg["error"])
                if msg.get("status") == "stopped":
                    cap.stopped = True

    def _read_stderr(self, cap: ActiveCapture) -> None:
        assert cap.process.stderr is not None
        err_text = cap.process.stderr.read().strip()
        if not err_text:
            return
        with self._lock:
            for line in err_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                    if "error" in msg:
                        cap.error_code = str(msg["error"])
                        cap.error_message = str(msg.get("message") or msg["error"])
                        return
                except Exception:
                    pass
            if not cap.error_message:
                cap.error_code = "CAPTURE_ERROR"
                cap.error_message = err_text

    def start(self, bundle_id: str = "all", app_name: str = "系统音频") -> Dict[str, Any]:
        if not is_desktop_capture_available():
            raise RuntimeError("当前设备暂不支持桌面内录，请改用「浏览器标签页」或「麦克风」录制。")

        # Stop any previous unfinished session cleanly
        if self._current is not None and not self._current.stopped:
            try:
                self.stop()
            except Exception:
                pass

        sid = uuid.uuid4().hex[:10]
        out_wav = self.captures_dir / f"capture_{sid}.wav"
        cmd = [str(HELPER_BIN), "--output", str(out_wav), "--max-seconds", "360"]
        if bundle_id and bundle_id != "all":
            cmd.extend(["--bundle-id", bundle_id])

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        cap = ActiveCapture(
            session_id=sid,
            bundle_id=bundle_id or "all",
            app_name=app_name or "系统音频",
            output_wav=out_wav,
            process=proc,
            started_at=time.time(),
        )
        with self._lock:
            self._current = cap

        threading.Thread(target=self._read_stdout, args=(cap,), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(cap,), daemon=True).start()

        # Wait briefly to catch immediate permission or app-not-found failures
        time.sleep(0.45)
        rc = proc.poll()
        with self._lock:
            if rc is not None and rc != 0:
                msg = cap.error_message or f"音频采集启动失败 (退出码 {rc})"
                self._current = None
                raise PermissionError(msg)

        return self.status()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            cap = self._current
            if cap is None:
                return {"active": False}
            alive = cap.process.poll() is None and not cap.stopped
            elapsed = cap.seconds if cap.seconds > 0 else round(time.time() - cap.started_at, 2)
            return {
                "active": alive,
                "session_id": cap.session_id,
                "bundle_id": cap.bundle_id,
                "app_name": cap.app_name,
                "seconds": round(elapsed, 2),
                "level": round(cap.level, 3),
                "error_code": cap.error_code,
                "error_message": cap.error_message,
            }

    def stop(self) -> Path:
        with self._lock:
            cap = self._current
        if cap is None:
            raise RuntimeError("当前没有正在进行的桌面音频录制。")

        if cap.process.poll() is None:
            try:
                cap.process.send_signal(signal.SIGTERM)
                cap.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cap.process.kill()
                cap.process.wait(timeout=2)

        with self._lock:
            cap.stopped = True
            err_msg = cap.error_message
            out_wav = cap.output_wav
            self._current = None

        if not out_wav.exists() or out_wav.stat().st_size <= 44:
            raise RuntimeError(
                err_msg or "未录到有效音频（请确认目标音乐软件正在出声，且已授予「屏幕与系统音频录制」权限）。"
            )
        return out_wav
