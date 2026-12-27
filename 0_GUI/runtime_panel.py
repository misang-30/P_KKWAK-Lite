"""Non-blocking supervisor. Only the runtime process owns the robot connection."""

from pathlib import Path
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

ROOT = Path(__file__).resolve().parents[1]


class RuntimePanel:
    def __init__(self, app):
        self.app = app
        self.child = None
        self.closing = False
        self.events = queue.Queue()
        frame = ttk.Frame(app.tabs, padding=6)
        app.tabs.add(frame, text="로봇 제어")
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        self.ident = tk.StringVar()
        self.info = tk.StringVar(
            value="대기 중 · 대시보드에서 카메라를 연결하고 맵을 잠그세요."
        )
        ttk.Label(bar, text="로봇 ID").pack(side="left")
        ttk.Entry(bar, textvariable=self.ident, width=7).pack(side="left", padx=5)
        self.buttons = []
        for title, mode in [
            ("통신 점검", "--check-link"),
            ("Shadow 20초", "--shadow"),
            ("실물 구동 5초", "--live"),
        ]:
            btn = ttk.Button(bar, text=title, command=lambda m=mode: self.start(m))
            btn.pack(side="left", padx=3)
            self.buttons.append(btn)
        ttk.Button(bar, text="정지 요청", command=self.stop).pack(side="left", padx=6)
        ttk.Label(frame, textvariable=self.info).pack(anchor="w", pady=4)

    def busy(self):
        return self.child is not None

    def start(self, mode):
        if self.busy():
            return
        a = self.app
        if mode != "--check-link":
            if (
                not isinstance(getattr(a, "_capture_source", None), int)
                or not a.reader.locked
            ):
                self.info.set("실제 카메라를 연결하고 맵을 잠그세요.")
                return
            a.config["observer_export"] = True
        cmd = [sys.executable, "-u", str(ROOT / "main.py"), mode, "--managed"]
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
        if mode == "--live":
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

    def stop(self):
        if self.child and not self.stopping:
            self.stopping = True
            self.send("STOP")
            self.info.set(
                "정지 요청 중 · 응답이 없으면 물리적으로 서보 전원을 차단하세요."
            )

    def poll(self):
        while not self.events.empty():
            line = self.events.get_nowait()
            if isinstance(line, int):
                self.child.stdin.close()
                self.child = None
                for btn in self.buttons:
                    btn.state(["!disabled"])
                status = "종료" if line == 0 else f"종료 코드 {line}"
                self.info.set((status + " · " + (self.fault or self.last))[:110])
                if self.fault and "unconfirmed" in self.fault.lower():
                    messagebox.showerror(
                        "정지 확인 필요", self.fault, parent=self.app.root
                    )
                if self.closing:
                    self.app._on_close()
                return
            if line.startswith("APPROVAL ") and not self.stopping:
                reply = simpledialog.askstring(
                    "실물 동작 승인",
                    "자동 기립과 서보 구동이 시작됩니다. 전원 차단 수단과 주변을 확인하세요.\n"
                    "승인하려면 MOVE를 입력하세요. 취소하면 중단합니다.",
                    parent=self.app.root,
                )
                self.send("MOVE" if reply == "MOVE" else "STOP")
                continue
            if "unconfirmed" in line.lower():
                self.fault = line
            elif line.startswith("Session ended") and not self.fault:
                self.fault = line
            if line and not line.startswith(("Log:", "Failure details:")):
                self.last = line
                if not self.stopping:
                    self.info.set(line[:110])
        self.app.root.after(60, self.poll)
