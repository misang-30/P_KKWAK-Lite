"""Non-blocking supervisor. Only the runtime process owns the robot connection."""

from importlib.util import find_spec
from pathlib import Path
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

ROOT = Path(__file__).resolve().parents[1]
MODEL_PAIRS = {
    "2억 5,520만": ROOT / "models/D_joint_path_255200000",
    "2억": ROOT / "training/JointTraining/reference",
}
MODEL_MODES = ("--shadow", "--live", "auto")


def runtime_python(mode, usb=False):
    required = []
    if mode not in ("--check-link", "manual"):
        required.append("torch")
    if usb and mode != "--shadow":
        required.append("serial")
    if all(find_spec(name) is not None for name in required):
        return sys.executable
    # The camera GUI can run in a separate Conda environment on Windows.
    if os.name == "nt":
        prefix = Path(sys.prefix)
        roots = [Path.home() / "miniconda3" / "envs"]
        if (prefix / "conda-meta").is_dir():
            roots.insert(0, prefix.parent if prefix.parent.name == "envs" else prefix / "envs")
        for root in roots:
            env = root / "kkwak_lite"
            if (env / "python.exe").is_file() and all(
                (env / "Lib/site-packages" / name / "__init__.py").is_file() for name in required
            ):
                return str(env / "python.exe")
    packages = ", ".join("pyserial" if name == "serial" else "PyTorch" for name in required)
    raise RuntimeError(f"{packages} 필요 · kkwak_lite 환경에서 GUI를 실행하세요.")


class MotionApproval(simpledialog.Dialog):
    def __init__(self, parent, title, detail, action):
        self.detail = detail
        self.action = action
        super().__init__(parent, title)

    def body(self, master):
        ttk.Label(master, text=self.detail, justify="left", wraplength=470,
                  padding=14).pack()

    def buttonbox(self):
        buttons = ttk.Frame(self, padding=(14, 0, 14, 14))
        buttons.pack(fill="x")
        ttk.Button(buttons, text=self.action, command=self.ok).pack(side="right")
        self.initial_focus = ttk.Button(buttons, text="취소", command=self.cancel)
        self.initial_focus.pack(side="right", padx=8)
        self.bind("<Escape>", self.cancel)

    def apply(self):
        self.result = True


class RuntimePanel:
    def __init__(self, app):
        self.app = app
        self.child = None
        self.closing = False
        self.events = queue.Queue()
        frame = ttk.Frame(app.tabs, padding=6)
        self.frame = frame
        self.direction = None
        self.manual_ready = False
        frame.bind("<KeyPress>", self.key_down)
        frame.bind("<KeyRelease>", self.key_up)
        frame.bind("<FocusOut>", self.leave_manual)
        frame.bind("<Unmap>", self.leave_manual)
        app.tabs.add(frame, text="로봇 제어")
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        self.mouse = False
        self.pad = ttk.Frame(frame)
        for key, label, row, col in [
            ("Up", "↑ 전진", 0, 1), ("Down", "↓ 후진", 1, 1),
            ("Left", "← 좌회전", 1, 0), ("Right", "우회전 →", 1, 2),
        ]:
            button = ttk.Label(self.pad, text=label, width=11, anchor="center",
                               padding=5, relief="raised", cursor="hand2")
            button.grid(row=row, column=col, padx=2, pady=1)
            button.bind("<ButtonPress-1>", lambda e, k=key: self.press_pad(k))
            button.bind("<ButtonRelease-1>", self.release_pad)
            button.bind("<Leave>", self.release_pad)
        self.ident = tk.StringVar()
        self.info = tk.StringVar(
            value="대기 중 · 대시보드에서 카메라를 연결하고 맵을 잠그세요."
        )
        ttk.Label(bar, text="로봇 ID").pack(side="left")
        ttk.Entry(bar, textvariable=self.ident, width=7).pack(side="left", padx=5)
        ttk.Label(bar, text="보행 모델").pack(side="left", padx=(6, 3))
        self.model = ttk.Combobox(bar, values=tuple(MODEL_PAIRS), state="readonly", width=13)
        self.model.current(0)
        self.model.pack(side="left", padx=(0, 6))
        ttk.Button(bar, text="정지 요청", command=self.stop).pack(side="right", padx=6)
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(4, 0))
        self.buttons = [self.model]
        for title, mode in [
            ("통신 점검", "--check-link"),
            ("Shadow 20초", "--shadow"),
            ("Auto · 목표까지", "auto"),
            ("Auto · 방향키", "gait"),
            ("Manual · 방향키", "manual"),
            ("5초 시험", "--live"),
        ]:
            btn = ttk.Button(actions, text=title, command=lambda m=mode: self.start(m))
            btn.pack(side="left", padx=3)
            self.buttons.append(btn)
        ttk.Label(frame, textvariable=self.info).pack(anchor="w", pady=4)

    def busy(self):
        return self.child is not None

    def press_pad(self, key):
        if self.manual_ready and self.direction is None:
            self.mouse = True
            self.direction = key
            self.send_direction()

    def release_pad(self, event=None):
        if self.manual_ready and self.mouse:
            self.direction = None
            self.mouse = False
            self.send_direction()

    def leave_manual(self, event=None):
        if self.manual_ready:
            self.stop("조작창 포커스 이탈 또는 탭 전환")

    def key_down(self, event):
        if not self.manual_ready:
            return
        if event.keysym in ("Escape", "space"):
            self.stop("Space / Esc")
        elif self.direction is None and event.keysym in ("Up", "Down", "Left", "Right"):
            self.direction = event.keysym
            self.send_direction()
        return "break"

    def key_up(self, event):
        if self.manual_ready and not self.mouse and event.keysym == self.direction:
            self.direction = None
            self.send_direction()
        return "break"

    def send_direction(self):
        self.send(f"KEY {self.direction or 'Idle'} {time.monotonic()}")

    def start(self, mode):
        if self.busy():
            return
        a = self.app
        if mode in ("manual", "gait") and a.link["mode"] != "Wi-Fi":
            self.info.set("방향키 제어는 Wi-Fi에서 사용할 수 있습니다.")
            return
        if mode not in ("--check-link", "manual"):
            if (
                not isinstance(getattr(a, "_capture_source", None), int)
                or not a.reader.locked
            ):
                self.info.set("실제 카메라를 연결하고 맵을 잠그세요.")
                return
            a.config["observer_export"] = True
        flag = "--live" if mode in ("auto", "manual", "gait") else mode
        try:
            python = runtime_python(mode, usb=a.link["mode"] == "USB")
        except RuntimeError as exc:
            self.info.set(str(exc))
            return
        cmd = [python, "-u", str(ROOT / "main.py"), flag, "--managed"]
        if mode in MODEL_MODES:
            pair = MODEL_PAIRS[self.model.get()]
            if not all((pair / name).is_file() for name in ("actor.pt", "observer.pt", "pair.json")):
                self.info.set(f"{self.model.get()} 모델 파일 누락 · {pair.relative_to(ROOT)} 확인")
                return
            cmd += ["--actor", str(pair / "actor.pt"), "--observer", str(pair / "observer.pt")]
        if mode != "--shadow":
            link = a.link
            ident = self.ident.get().strip().upper()
            if len(ident) != 4 or any(c not in "0123456789ABCDEF" for c in ident):
                self.info.set("로봇에 표시된 4자리 ID를 입력하세요.")
                return
            if link["mode"] == "USB":
                if not link["port"] or link["baud"] != 115200:
                    self.info.set("통신 설정에서 USB 포트와 115200 baud를 확인하세요.")
                    return
                cmd += ["--port", link["port"]]
            else:
                if link["udp"] != 42120:
                    self.info.set("통신 설정에서 UDP 42120을 확인하세요.")
                    return
                cmd += ["--host", link["host"]]
            cmd += ["--robot-id", ident]
        if mode == "manual":
            cmd += ["--manual"]
        elif mode == "gait":
            cmd += ["--gait-auto", "--seconds", "180"]
        elif mode == "auto":
            cmd += ["--seconds", "0"]
            if link["mode"] == "Wi-Fi":
                # Recover the link, but never authorize unattended rearming.
                cmd.append("--auto-recover")
        elif mode == "--live":
            cmd += ["--seconds", "5"]
        try:
            self.child = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf8",
                errors="replace",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            )
        except OSError as exc:
            self.info.set(str(exc))
            return
        self.stopping = False
        self.mode = mode
        self.last = ""
        self.fault = ""
        self.info.set("시작 중 · " + mode)
        for btn in self.buttons:
            btn.state(["disabled"])
        threading.Thread(target=self.read, args=(self.child,), daemon=True).start()
        a.root.after(60, self.poll)

    def read(self, child):
        with child.stdout:
            for line in child.stdout:
                self.events.put(line.strip())
        self.events.put(child.wait())

    def send(self, answer):
        if self.child:
            try:
                self.child.stdin.write(answer + "\n")
                self.child.stdin.flush()
            except (OSError, ValueError):
                pass

    def red_game_over(self, row, col):
        if not self.child or self.stopping or self.mode == "--check-link":
            return
        reason = f"게임 종료 · 빨간 칸 진입 ({row+1}행 {col+1}열)"
        if not self.fault:
            self.fault = reason
        self.stop(reason)

    def stop(self, reason=""):
        self.manual_ready = False
        self.direction = None
        if self.child and not self.stopping:
            self.stopping = True
            self.send("STOP")
            prefix = f"{reason} · " if reason else ""
            self.info.set(prefix + "정지 요청 중 · 응답이 없으면 물리적으로 서보 전원을 차단하세요.")

    def request_approval(self, prompt):
        if prompt.startswith("Type RESUME "):
            token = "RESUME"
            title = "Wi-Fi Auto 주행 재개"
            detail = ("로봇 정지와 통신, 카메라 위치를 확인했습니다.\n"
                      "로봇 자세와 주변을 확인하세요. 승인 후 재검사하고 경로를 다시 계산합니다.")
        elif "Type MOVE" in prompt:
            token = "MOVE"
            title = "실물 동작 승인"
            if prompt.startswith("Type MOVE to resume"):
                detail = "USB 주행 재개 · 로봇 자세와 케이블, 주변을 확인하세요."
                if " | " in prompt:
                    detail = (prompt.split(" | ", 1)[1] + "\n모터 출력을 정지했습니다. 케이블 걸림과 바닥 미끄러짐을 확인하세요.\n"
                              "재개하면 기립 후 현재 위치에서 경로를 다시 계산합니다.")
            elif self.mode == "gait":
                import textwrap
                detail = ("Auto · 방향키 (시험 모드, 최대 180초)\n"
                          "카메라 경로에 따라 짧은 이동과 정지를 반복합니다.\n"
                          "각 정지 시 서보 출력이 꺼집니다. 예상 경로를 확인하세요.\n"
                          + textwrap.fill(prompt.split(" | ")[0], width=52))
            elif self.mode == "manual":
                detail = ("Manual · Wi-Fi 방향키 조작 (장애물 자동 회피 없음)\n"
                          "방향을 누르면 이동하고 놓으면 서보 출력이 꺼집니다.")
            else:
                mode = "Auto · 시간 제한 없이 목표까지 주행" if self.mode == "auto" else "5초 시험"
                detail = f"{mode} · 보행 모델 {self.model.get()}\n자동 기립과 서보 구동이 시작됩니다."
        else:
            self.stop()
            return
        resume = token == "RESUME" or prompt.startswith("Type MOVE to resume")
        dialog = MotionApproval(
            self.app.root, title, detail + "\n전원 차단 수단과 주변을 확인하세요.",
            "재개" if resume else "시작",
        )
        if dialog.result is True and not self.stopping:
            self.send(token)
        else:
            self.stop()

    def poll(self):
        while not self.events.empty():
            line = self.events.get_nowait()
            if isinstance(line, int):
                self.manual_ready = False
                self.direction = None
                self.pad.pack_forget()
                self.child.stdin.close()
                self.child = None
                for btn in self.buttons:
                    btn.state(["!disabled"])
                status = "종료" if line == 0 else f"종료 코드 {line}"
                result = self.fault or self.last
                self.info.set(result if result.startswith("게임 종료") else (status + " · " + result)[:110])
                if self.fault and "unconfirmed" in self.fault.lower():
                    messagebox.showerror(
                        "정지 확인 필요", self.fault, parent=self.app.root
                    )
                if self.closing:
                    self.app._on_close()
                return
            if line == "MANUAL_READY" and not self.stopping:
                if self.app.tabs.select() != str(self.frame):
                    self.stop()
                    continue
                self.mouse = False
                self.pad.pack(pady=2)
                self.frame.focus_set()
                self.manual_ready = True
                self.info.set("Manual · ↑ 전진  ↓ 후진  ← 좌회전  → 우회전  |  놓으면 정지  |  Space / Esc 종료")
                continue
            if line.startswith("APPROVAL "):
                if not self.stopping:
                    self.request_approval(line.removeprefix("APPROVAL "))
                continue
            if line.startswith("RECOVERY "):
                line = "Auto · 통신 및 정지 상태 확인 중 · " + line.split(": ", 1)[-1]
            elif line.startswith("Waiting for link:"):
                line = "Auto · 로봇 응답 대기 중 · Wi-Fi 연결을 확인하세요."
            elif line.startswith("Link and camera verified."):
                line = "Auto · 통신 및 카메라 확인 완료 · 현재 위치에서 경로 재계획 중"
            if "unconfirmed" in line.lower():
                self.fault = line
            elif line.startswith("Session ended") and not self.fault:
                self.fault = line
            if line and not line.startswith(("Log:", "Failure details:")):
                self.last = line
                if not self.stopping:
                    self.info.set(line[:110])
        if self.manual_ready:
            if self.app.root.focus_get() != self.frame:
                self.leave_manual()
            else:
                if self.direction and os.name == "nt":
                    import ctypes
                    vk = {"Left": 37, "Up": 38, "Right": 39, "Down": 40}
                    if not ctypes.windll.user32.GetAsyncKeyState(1 if self.mouse else vk[self.direction]) & 0x8000:
                        self.direction = None
                        self.mouse = False
                self.send_direction()
        self.app.root.after(60, self.poll)
