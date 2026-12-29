"""KKWAK CVgame — original dashboard, using the sibling 1_Vision engine."""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import subprocess
import shutil
import time
from collections import deque
from datetime import datetime
from typing import Any, Optional
from pathlib import Path
GUI = Path(__file__).resolve().parent
sys.path[:0] = [str(GUI), str(GUI.parent / "1_Vision")]
from runtime_support import configure_tk_paths
from performance import (configure_native_environment, configure_opencv, env_int,
                         frame_delay_ms, FrameProfile)
if __name__ == "__main__":
    configure_native_environment()
configure_tk_paths()
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from vision_core import (
    DRAW_COLORS_BGR,
    BLUE_COIN,
    BoardTracker,
    CameraCalibration,
    DEFAULT_CONFIG,
    GREEN_GOAL,
    MapReader,
    MarkerDetector,
    OFF,
    PROJECT_DIR,
    RED_OBSTACLE,
    UNKNOWN,
    WHITE_PATH,
    camera_floor_from_angle,
    draw_overlay,
    draw_rectified,
    lens_calibration_command,
    load_configured_height_correction,
    make_demo_image,
    order_marker_ids,
    preview_to_frame,
    read_config,
    read_one_frame,
    save_json,
    save_runtime_json,
    terrain_cell_is_valid,
)

from results import save_output, save_map_snapshot
from capture import open_source

class CvGameApp:
    """
    5x5 프로젝트의 사용자 인터페이스.

    영상처리용 별도 GUI 스레드를 만들지 않고 tkinter의 after() 이벤트 루프에서
    카메라를 1프레임씩 처리한다. 따라서 Tk 위젯을 다른 스레드에서 수정하는
    흔한 오류를 피하고, 버튼을 눌렀을 때 바로 상태를 갱신할 수 있다.

    역할 구분:
      - 외부 모듈 3개: 보정 / 마커 검출 / 투시변환(기하학)
      - 이 클래스: 영상 열기, 25칸 색 읽기, 로봇 상태, GUI, 결과 저장
    """

    def __init__(self, root: tk.Tk, config: dict, camera_index: int = 0, config_path=None):
        self.root = root
        self.config = config
        self.config_path = Path(config_path) if config_path else PROJECT_DIR / "config.json"
        self._last_frame = None
        self._last_preview_frame = None
        self._visual_state = {}
        self._preview_transform = None
        self._cv_fps = env_int("KKWAK_CV_FPS", 30, 15, 60)
        self._cv_preview_fps = env_int("KKWAK_CV_PREVIEW_FPS", 10, 5, 30)
        self._cv_profile_enabled = os.environ.get("KKWAK_CV_PROFILE") == "1"
        self._cv_profile = None
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.root.title("KKWAK Studio")
        with Image.open(GUI / "assets/visor-duck.png") as logo:
            self.duck = ImageTk.PhotoImage(logo.resize((40, 40), Image.Resampling.LANCZOS))
            self.root.iconphoto(True, self.duck, *(
                ImageTk.PhotoImage(logo.resize((size, size), Image.Resampling.LANCZOS))
                for size in (16, 32, 64, 128)))
        self.root.geometry(f"{min(1440, root.winfo_screenwidth()-36)}x{min(875,root.winfo_screenheight()-95)}")
        self.root.minsize(1024, 620)

        # 분석 객체를 최초 1회 생성하고, 입력 소스가 바뀌면 상태를 적절히 초기화한다.
        self.detector = MarkerDetector(config["aruco_dictionary"])
        self.board = BoardTracker(config)
        self.reader = MapReader(config)
        self.collected_blue_cells: set[tuple[int, int]] = set()
        self._blue_candidate: Optional[tuple[int, int]] = None
        self._blue_candidate_frames = 0
        self.calibration: Optional[CameraCalibration] = None
        self.calibration_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.after_id: Optional[str] = None
        self._capture_source: Optional[int | str] = None
        self._capture_failure_count = 0
        self.frame_index = -1
        self.robot: Optional[dict] = None
        self.overlay: Optional[np.ndarray] = None
        self.rectified: Optional[np.ndarray] = None
        self.output_dir = PROJECT_DIR / "output"
        self._lens_calibration_process: Optional[subprocess.Popen] = None
        self._lens_calibration_resume_source: Optional[int] = None
        self._lens_calibration_output: Optional[Path] = None

        # Label이 표시하는 이미지 객체를 보존해야 PhotoImage가 GC에 지워지지 않는다.
        self._camera_photo: Optional[ImageTk.PhotoImage] = None
        self._rectified_photo: Optional[ImageTk.PhotoImage] = None

        # tkinter StringVar는 GUI에 보이는 설명과 내부 상태를 자동 연결한다.
        self.camera_var = tk.StringVar(value=str(camera_index))
        self.status_var = tk.StringVar(value="카메라를 연결하거나 개발자 탭에서 테스트 입력을 선택하세요.")
        self.calib_var = tk.StringVar(value="렌즈 보정 OFF: 내 카메라의 보정 JSON만 불러오세요.")
        self.board_var = tk.StringVar(value="호모그래피: missing")
        self.robot_var = tk.StringVar(value="로봇: 검출되지 않음")
        self.collection_var = tk.StringVar(value="파랑 수집: 0 / 0  |  남은 파랑: 0")
        self.path_var = tk.StringVar(value=f"저장 경로: {self.output_dir}")
        geometry = config.get("robot_geometry_correction") or {}
        self.camera_height_var = tk.StringVar(
            value="" if geometry.get("camera_height_cm") is None
            else str(geometry.get("camera_height_cm"))
        )
        self.robot_height_var = tk.StringVar(value=str(geometry.get("robot_height_cm") or ""))
        self.marker_height_var = tk.StringVar(
            value="" if geometry.get("use_robot_height") or geometry.get("marker_height_cm") is None
            else str(geometry["marker_height_cm"])
        )
        self.camera_angle_var = tk.StringVar(
            value=str(geometry.get("angle_from_vertical_deg", 47.5))
        )
        self.camera_azimuth_var = tk.StringVar(
            value=str(geometry.get("camera_azimuth_deg", 180.0))
        )
        self.cell_width_cm_var = tk.StringVar(
            value=str(geometry.get("cell_width_cm", 14.0))
        )
        self.cell_height_cm_var = tk.StringVar(
            value=str(geometry.get("cell_height_cm", 14.0))
        )
        self.offset_x = tk.StringVar(value=str(geometry.get("offset_x_cm", 0)))
        self.offset_y = tk.StringVar(value=str(geometry.get("offset_y_cm", 0)))
        self.map_mode = tk.StringVar(value="auto")
        self._saved_map = None
        self._last_frame = None
        self._input_kind = "대기"
        self._times = deque(maxlen=30)
        self.link = dict(mode="USB",port="",baud=115200,host="192.168.4.1",udp=42120)
        self.link.update(config.get("communication") or {})
        self._last_live_gui = -1e9
        self.geometry_status_var = tk.StringVar(
            value="중심보정 ON: 자세 계산 대기"
            if geometry.get("enabled", False) else "중심보정 OFF"
        )
        self._build_gui()
        from runtime_panel import RuntimePanel
        self.panel = RuntimePanel(self)
        self._sync_lock_button()
        self._refresh_matrix()
        self._try_load_default_calibration()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_gui(self) -> None:
        """상단 도구모음과 하단 3개 영역(카메라/정면 맵/행렬)을 배치한다."""
        style=ttk.Style(self.root)
        if 'clam' in style.theme_names():style.theme_use('clam')
        style.configure('TFrame',background='#eef2f7')
        style.configure('TLabel',background='#eef2f7',foreground='#26384a',font=('Malgun Gothic',10))
        style.configure('TLabelframe',background='#eef2f7',bordercolor='#c7d5e4',relief='solid')
        style.configure('TLabelframe.Label',background='#eef2f7',foreground='#213d53',font=('Malgun Gothic',10,'bold'))
        style.configure('TButton',font=('Malgun Gothic',9),padding=(7,4))
        self.root.configure(background='#eef2f7')
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        header=tk.Frame(outer,bg="#17354a",padx=10,pady=5)
        header.pack(fill="x",pady=(0,8))
        tk.Label(header,image=self.duck,bg="#17354a").pack(side="left")
        tk.Label(header,text="KKWAK Studio",font=("Segoe UI",16,"bold"),bg="#17354a",
                 fg="white").pack(side="left",padx=(7,16))
        tk.Label(header,text="맵 인식 및 보정",font=("Malgun Gothic",10),bg="#17354a",
                 fg="#b9d9e7").pack(side="left")
        tk.Label(header,textvariable=self.geometry_status_var,font=('Malgun Gothic',10),bg='#17354a',fg='#b9d9e7').pack(side='right')
        style.configure("TNotebook.Tab", font=("Malgun Gothic",10,"bold"), padding=(16,5))
        style.configure("Accent.TButton", foreground="white", background="#116D67")
        style.map("Accent.TButton", foreground=[("disabled","#334857")], background=[("disabled","#c9dade"),("active","#145953")])
        style.configure("TNotebook", background="#eef2f7", borderwidth=0)
        style.map("TNotebook.Tab", background=[("selected","#17354a"),("!selected","#dbe5ef")],
                  foreground=[("selected","white"),("!selected","#254258")])
        self.tabs = ttk.Notebook(outer)
        self.tabs.pack(fill="x", pady=(0,6))
        dash, dev = ttk.Frame(self.tabs, padding=6), ttk.Frame(self.tabs, padding=6)
        self.tabs.add(dash, text="대시보드")
        self.tabs.add(dev, text="개발자")
        def button(parent, label, fn, accent=False):
            b = ttk.Button(parent, text=label, command=fn,
                           style="Accent.TButton" if accent else "TButton")
            b.pack(side="left", padx=3)
            return b
        bar = ttk.Frame(dash)
        bar.pack(fill="x", pady=(0,5))
        ttk.Label(bar,text="카메라 번호").pack(side="left",padx=4)
        ttk.Entry(bar,textvariable=self.camera_var,width=4).pack(side="left",padx=3)
        button(bar,"카메라 연결",self.start_camera,True)
        button(bar,"카메라 중지",self.stop_source)
        button(bar,"렌즈 보정 시퀀스",self.start_lens_calibration)
        button(bar,"렌즈 보정 적용",self.load_calibration)
        button(bar,"렌즈 보정 해제",self.disable_calibration)
        button(bar,"로봇 중심 보정",self.edit_robot_height)
        button(bar,"통신 설정",self.edit_link)
        bar = ttk.Frame(dash)
        bar.pack(fill="x")
        ttk.Label(bar,text="맵 모드").pack(side="left",padx=4)
        for name, value in [("자동","auto"), ("수동","manual")]:
            ttk.Radiobutton(bar, text=name, variable=self.map_mode, value=value,
                            command=self.change_mode).pack(side="left",padx=6)
        self.corner_button=button(bar,"맵 영역 4점 지정",self.begin_corner_selection)
        self.read_button=button(bar,"맵 읽기",self.read_map,True)
        self.lock_button=button(bar,"맵 잠금",self.lock_map)
        button(bar,"맵 초기화",self.reset_map)
        ttk.Label(bar,text="좌상 → 우상 → 우하 → 좌하",foreground="#426079").pack(side="left",padx=8)
        actions=ttk.Frame(dev)
        actions.pack(side="left",padx=4)
        button(actions,"영상 열기",self.open_video)
        button(actions,"사진 열기",self.open_image)
        button(actions,"데모 테스트",self.show_demo,True)
        button(actions,"결과 저장",self.save_results)
        ttk.Separator(dev,orient="vertical").pack(side="left",fill="y",padx=14)
        meta=ttk.Frame(dev)
        meta.pack(side="left",padx=(0,12))
        ttk.Label(meta,text="숫자 행렬",font=("Malgun Gothic",10,"bold")).pack(anchor="w")
        ttk.Label(meta,text="행 ↓   열 →",font=("Malgun Gothic",9),foreground="#57738b").pack(anchor="w")
        ttk.Button(meta,text="행렬 복사",command=self.copy_matrix).pack(pady=(5,0))
        self.matrix_text=tk.Frame(dev,bg="#dee7ef",padx=1,pady=1)
        self.matrix_text.pack(side="left")
        self.matrix_values={}
        for r in range(-1,self.reader.rows):
            for c in range(-1,self.reader.cols):
                header_cell=min(r,c)<0
                cell=tk.Label(self.matrix_text,text="" if r==c==-1 else str(max(r,c)),width=4,
                    bg="#e4edf6" if header_cell else "white",fg="#516b81",
                    font=("Consolas",9,"bold"),pady=0,bd=0)
                cell.grid(row=r+1,column=c+1,sticky="nsew",padx=1,pady=1)
                if not header_cell:
                    self.matrix_values[r,c]=cell
        details=ttk.Frame(dev)
        details.pack(side="left",padx=14)
        for var in (self.board_var,self.robot_var):
            ttk.Label(details,textvariable=var,wraplength=270,font=("Malgun Gothic",9)).pack(anchor="w")
        ttk.Label(details,text="저장 위치  ·  1_Vision/output/debug",foreground="#536b80",
                  font=("Malgun Gothic",9)).pack(anchor="w",pady=(4,0))
        def fit_tab(event):
            current = self.tabs.nametowidget(self.tabs.select())
            self.root.after_idle(lambda: self.tabs.configure(height=max(76,current.winfo_reqheight())))
            if self.cap is None and not self._selecting_corners:
                self.root.after_idle(self._resize_still)
        self.tabs.bind("<<NotebookTabChanged>>",fit_tab)
        self.telemetry=tk.Label(outer, text="",anchor="w",padx=10,pady=7,
            bg="#17354a",fg="#e5f8ff",font=("Malgun Gothic",9,"bold"))
        self.telemetry.pack(side="bottom",fill="x")
        ttk.Label(outer,textvariable=self.status_var,foreground="#116B58").pack(side="bottom",anchor="w",pady=4)

        # 각 영역은 ttk.LabelFrame로 구분; 별도의 OpenCV imshow 창 없이 한 화면에 표시.
        panels = ttk.Frame(outer)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure(0, weight=5, uniform="pane")
        panels.columnconfigure(1, weight=4, uniform="pane")
        panels.columnconfigure(2, weight=4, uniform="pane")
        panels.rowconfigure(0, weight=1)

        camera_box = ttk.LabelFrame(panels, text="1. 원본 영상 + ArUco 검출")
        camera_box.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.camera_label = tk.Label(camera_box, text="카메라/이미지 입력 대기",
                                     bg="#1B222B", fg="white", font=("Arial", 12))
        self.camera_label.pack(fill="both", expand=True, padx=6, pady=6)
        self.camera_label.bind("<Button-1>", self.on_corner_click)
        self.camera_label.bind("<Button-3>", self.undo_corner)
        self.root.bind("<Escape>", lambda event: self.cancel_corner_selection())

        rectified_box = ttk.LabelFrame(panels, text="2. 호모그래피 정면 보정")
        rectified_box.grid(row=0, column=1, sticky="nsew", padx=6)
        self.rectified_label = tk.Label(rectified_box, text="모서리 마커 4개 필요",
                                        bg="#1B222B", fg="white", font=("Arial", 12))
        self.rectified_label.pack(fill="both", expand=True, padx=6, pady=6)

        matrix_box = ttk.LabelFrame(panels, text=f"3. {self.reader.rows}×{self.reader.cols} 색상 행렬")
        matrix_box.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        ttk.Label(matrix_box, text="행(row): 위→아래 / 열(col): 왼쪽→오른쪽",
                  justify="center").pack(pady=(10, 3))
        matrix_area = ttk.Frame(matrix_box)
        
        self.cells: list[list[tk.Label]] = []
        for r in range(self.reader.rows):
            row_widgets: list[tk.Label] = []
            matrix_area.rowconfigure(r, weight=1)
            for c in range(self.reader.cols):
                matrix_area.columnconfigure(c, weight=1)
                cell_label = tk.Label(matrix_area, text="?", bg="#777777", fg="white",
                                      relief="ridge", borderwidth=2,
                                      font=("Consolas", 12, "bold"),
                                      height=1, width=3)
                cell_label.grid(row=r, column=c, padx=2, pady=2, sticky="nsew")
                row_widgets.append(cell_label)
            self.cells.append(row_widgets)

        legend=tk.Frame(matrix_box,bg="#ffffff",padx=5,pady=3)
        self.palette={-1:("#e4eaf0","#56697c"),0:("#344355","white"),1:("#c93748","white"),
                      2:("#ebf0f6","#203448"),3:("#00835c","white"),4:("#2466cb","white")}
        for i,(code,label) in enumerate([(-1,"미분류"),(0,"꺼짐"),(1,"장애물"),(2,"경로"),(3,"도착"),(4,"코인")]):
            col=i%3
            legend.columnconfigure(col,weight=1,uniform="legend")
            item=tk.Frame(legend,bg="white")
            item.grid(row=i//3,column=col,sticky="w",padx=4,pady=2)
            bg,fg=self.palette[code]
            tk.Label(item,text=str(code),bg=bg,fg=fg,width=3,pady=0,
                     font=("Consolas",10,"bold")).pack(side="left")
            tk.Label(item,text=label,bg="white",fg="#314962",font=("Malgun Gothic",9)).pack(side="left",padx=4)
        info=tk.Frame(matrix_box,bg="white",pady=3)
        self.readouts=[]
        for i,title in enumerate(["호모그래피","맵 상태","로봇 위치","방향"]):
            info.columnconfigure(i,weight=1,uniform="pose")
            tk.Label(info,text=title,bg="white",fg="#516a81",font=("Malgun Gothic",9)).grid(row=0,column=i)
            val=tk.Label(info,text="—",bg="white",fg="#17354a",font=("Malgun Gothic",10,"bold"))
            val.grid(row=1,column=i)
            self.readouts.append(val)
        score = tk.Frame(matrix_box,bg="#163953",pady=7)
        self.scores=[]
        for i,name in enumerate(("전체 코인","획득","남은 코인","진행률")):
            score.columnconfigure(i,weight=1,uniform="score")
            tk.Label(score,text=name,bg="#163953",fg="#c1d8ed",font=("Malgun Gothic",9)).grid(row=0,column=i)
            value=tk.Label(score,text="0",bg="#163953",fg="#79e5d5",font=("Consolas",14,"bold"))
            value.grid(row=1,column=i)
            self.scores.append(value)
        score.pack(side="bottom",fill="x",padx=6,pady=5)
        info.pack(side="bottom",fill="x",padx=6,pady=3)
        legend.pack(side="bottom",fill="x",padx=6,pady=3)
        matrix_area.pack(padx=6,pady=4,fill="both",expand=True)
        self._refresh_status()

    def _resize_still(self):
        if self.overlay is not None and not self._selecting_corners:
            self._set_preview(self.camera_label,self.overlay,"camera")
        if self.rectified is not None:
            self._set_preview(self.rectified_label,self.rectified,"rectified")

    def copy_matrix(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(json.dumps(self.reader.terrain))
        self.status_var.set("숫자 행렬을 JSON으로 복사했습니다.")

    def _refresh_status(self):
        camera = isinstance(self._capture_source,int)
        source = ("연결" if self.cap else "재연결 중") if camera else self._input_kind
        times = self._times
        fps = ((len(times)-1)/(times[-1]-times[0])
               if len(times)>1 and times[-1]>times[0] and time.perf_counter()-times[-1]<1 else 0.)
        pose = None if self._selecting_corners else self.robot
        pos, angle, tracked = "—","—","미검출"
        if pose and pose["inside_board"]:
            pos=f"({pose['row']}, {pose['col']})"
            angle=f"{pose['heading_deg_clockwise_from_up']:.1f}°"
            tracked="검출"
        elif pose:
            tracked="맵 밖"
        mode = "수동" if self.map_mode.get()=="manual" else "자동"
        state = "잠금" if self.reader.locked else ("저장됨" if self._saved_map else "미리보기")
        status=self.board.status
        board={"manual":"수동","fresh":"정상","missing":"대기","cached_verified":"검증됨",
               "locked":"고정","cached":"이전 값"}.get(status,"확인 중")
        if self._selecting_corners:
            board="지정 중"
        elif getattr(self.board,"cache_invalid",False):
            board="재보정"
        elif self._input_kind in ("중지","재연결 중"):
            board="중단"
        for view,text,color in zip(self.readouts,(board,state,pos if pose and pose["inside_board"] else tracked,angle),
               ("#00805d" if board in ("정상","검증됨","수동","고정") else "#99640b",
                "#1461b8" if self.reader.locked else "#516a81","#17354a","#17354a")):
            view.configure(text=text,fg=color)
        self.telemetry.configure(text="     |     ".join([
            f"입력  {source}", f"{fps:.1f} FPS", "렌즈  "+("ON" if self.calibration else "OFF"),
            f"맵  {mode} · {state}", f"로봇  {tracked}", f"위치  {pos}", f"방향  {angle}", f"통신 설정  {self.link['mode']}"]))
        self._status_timer=self.root.after(200,self._refresh_status)

    def _reset_source(self):
        """새 입력에는 새 좌표계·색상맵을 사용한다. 데모 잠금도 해제한다."""
        self._reset_geometry()
        self.reader = MapReader(self.config)
        self._reset_blue_collection()
        if hasattr(self,"_times"):
            self._times.clear()
        self._last_frame = None
        self._last_preview_frame = None
        self._visual_state = {}
        self._last_live_gui = -1e9
        self._cv_profile = None
        self.frame_index = -1
        self.overlay = None
        self._preview_transform = None
        self._sync_lock_button()
        self._refresh_matrix()

    def _reset_blue_collection(self) -> None:
        self.collected_blue_cells = set()
        self._blue_candidate = None
        self._blue_candidate_frames = 0

    def _update_blue_collection(self) -> None:
        """Confirm a robot-on-blue observation and persist it for the policy."""
        if not hasattr(self, "collected_blue_cells"):
            self._reset_blue_collection()
        if (
            not self.reader.locked
            or self.robot is None
            or not self.robot.get("inside_board", False)
        ):
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        cell = (int(self.robot["row"]), int(self.robot["col"]))
        if not terrain_cell_is_valid(self.reader.terrain, cell):
            # ArUco can briefly jump outside the board at an edge or during a
            # homography refresh. Treat that frame as unusable, not fatal.
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        if (
            cell in self.collected_blue_cells
            or self.reader.terrain[cell[0]][cell[1]] != BLUE_COIN
        ):
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            return
        if cell == self._blue_candidate:
            self._blue_candidate_frames += 1
        else:
            self._blue_candidate = cell
            self._blue_candidate_frames = 1
        required = max(1, int(self.config.get("blue_collection_confirm_frames", 2)))
        if self._blue_candidate_frames >= required:
            self.collected_blue_cells.add(cell)
            self._blue_candidate = None
            self._blue_candidate_frames = 0
            self.status_var.set(f"파랑 수집 완료: ({cell[0]}, {cell[1]})")

    def _save_config_without_runtime_pose(self) -> None:
        """Persist user settings without transient per-frame PnP values."""
        saved = json.loads(json.dumps(self.config))
        for key in list(saved):
            if key.startswith("_"):
                saved.pop(key, None)
        # This value is regenerated from the live camera pose every frame.
        saved["robot_height_correction"] = {"enabled": False}
        save_json(self.config_path, saved)

    def edit_link(self):
        from ipaddress import IPv4Address
        import re
        dialog = tk.Toplevel(self.root)
        dialog.title("통신 설정")
        dialog.transient(self.root)
        form = ttk.Frame(dialog,padding=18)
        form.pack()
        fields={k:tk.StringVar(value=str(v)) for k,v in self.link.items()}
        entries={}
        def switch():
            for key,entry in entries.items():
                active=(key in ("port","baud"))==(fields["mode"].get()=="USB")
                entry.configure(state="normal" if active else "disabled")
        for i,kind in enumerate(("USB","Wi-Fi")):
            ttk.Radiobutton(form,text=kind,variable=fields["mode"],value=kind,command=switch).grid(row=0,column=i,pady=8)
        for i,(key,name) in enumerate([("port","USB 포트 (예 COM3)"),("baud","Baud rate"),
                                       ("host","로봇 IPv4"),("udp","UDP 포트")],1):
            ttk.Label(form,text=name).grid(row=i,column=0,pady=4,sticky="w")
            entries[key]=ttk.Entry(form,textvariable=fields[key],width=18)
            entries[key].grid(row=i,column=1,padx=8)
        switch()
        note=tk.StringVar(value="저장한 설정은 다음 통신 점검 또는 실물 구동에 적용됩니다.")
        ttk.Label(form,textvariable=note,foreground="#116B58",wraplength=360).grid(row=5,columnspan=2,pady=10)
        def save():
            values=dict(self.link,mode=fields["mode"].get())
            try:
                if values["mode"]=="USB":
                    port=fields["port"].get().strip().upper()
                    if port and not re.fullmatch(r"COM[1-9][0-9]*",port):
                        raise ValueError("COM3 형식으로 입력하거나 비워 두세요.")
                    baud=int(fields["baud"].get())
                    if baud<=0:
                        raise ValueError("전송 속도는 양수여야 합니다.")
                    values.update(port=port,baud=baud)
                else:
                    udp=int(fields["udp"].get())
                    if not 1<=udp<=65535:
                        raise ValueError("UDP 포트 범위는 1~65535입니다.")
                    values.update(host=str(IPv4Address(fields["host"].get().strip())),udp=udp)
                settings=dict(self.config,communication=values,robot_height_correction={"enabled":False})
                save_json(self.config_path,{k:v for k,v in settings.items() if not k.startswith("_")})
            except (ValueError,OSError) as exc:
                note.set(f"설정 확인 · {exc}")
                return
            self.link=self.config["communication"]=values
            self.status_var.set(f"{values['mode']} 설정 저장 완료 · 로봇 제어 탭에서 점검하세요.")
            dialog.destroy()
        ttk.Button(form,text="저장",command=save).grid(row=6,column=0)
        ttk.Button(form,text="취소",command=dialog.destroy).grid(row=6,column=1)
        dialog.grab_set()

    def edit_robot_height(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("로봇 중심 보정")
        dialog.transient(self.root)
        form = ttk.Frame(dialog, padding=16)
        form.pack()
        fields = [
            ("카메라 높이 (cm)", self.camera_height_var),
            ("로봇 높이 (cm)", self.robot_height_var),
            ("ArUco 높이 (cm, 선택)", self.marker_height_var),
            ("색상칸 가로 (cm)", self.cell_width_cm_var),
            ("색상칸 세로 (cm)", self.cell_height_cm_var),
            ("수직 기준 각도 (°)", self.camera_angle_var),
            ("카메라 방향 (°)", self.camera_azimuth_var),
            ("맵 X 오프셋 (cm, 오른쪽 +)", self.offset_x),
            ("맵 Y 오프셋 (cm, 아래쪽 +)", self.offset_y),
        ]
        ttk.Label(form, text="높이는 모두 맵 바닥에서 수직으로 측정하세요.\n"
                  "마커가 로봇 상단에 붙어 있으면 ArUco 높이를 비워 두세요.\n"
                  "별도로 입력하면 그 높이만 보정에 사용합니다.").grid(
                      row=0, column=0, columnspan=2, sticky="w", pady=(0,10))
        previous = [(var, var.get()) for _, var in fields]

        for row, (name, var) in enumerate(fields, 1):
            ttk.Label(form, text=name).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(form, textvariable=var, width=16).grid(row=row, column=1)
        ttk.Label(form,text="카메라 방향  위 0° · 오른쪽 90° · 아래 180° · 왼쪽 270°").grid(
            row=10,columnspan=2,sticky="w",pady=5)
        buttons = ttk.Frame(form)
        buttons.grid(row=11, columnspan=2, pady=6)

        def cancel():
            for var, value in previous:
                var.set(value)
            dialog.destroy()

        def apply(method):
            if method(show_errors=True):
                dialog.destroy()

        def disable():
            cancel()
            self.disable_geometry_correction()

        for label, action in [
            ("자동 자세(PnP) 적용", lambda: apply(self.apply_geometry_settings)),
            ("각도·높이 보정 적용", lambda: apply(self.apply_angle_height_settings)),
            ("보정 끄기", disable), ("취소", cancel)
        ]:
            ttk.Button(buttons, text=label, command=action).pack(side="left", padx=2)
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        def escape(event):
            cancel()
            return "break"
        dialog.bind("<Escape>", escape)
        dialog.grab_set()

    def _read_heights(self, camera_height):
        body = self.robot_height_var.get().strip()
        marker = self.marker_height_var.get().strip()
        if not body and not marker:
            raise ValueError("로봇 높이 또는 ArUco 높이를 입력하세요.")
        height = float(body) if body else None
        if height is not None and not 0 < height < camera_height:
            raise ValueError("로봇 높이는 0보다 크고 카메라 높이보다 낮아야 합니다.")
        return height, float(marker) if marker else height

    def apply_geometry_settings(self, *, show_errors=True):
        return self._apply_center("solvepnp", show_errors)

    def apply_angle_height_settings(self, *, show_errors=True):
        return self._apply_center("manual_angle", show_errors)

    def _apply_center(self, mode, show_errors):
        try:
            camera = float(self.camera_height_var.get())
            body, marker = self._read_heights(camera)
            width = float(self.cell_width_cm_var.get())
            height = float(self.cell_height_cm_var.get())
            angle = float(self.camera_angle_var.get())
            azimuth = float(self.camera_azimuth_var.get())
            dx = float(self.offset_x.get().strip() or 0)
            dy = float(self.offset_y.get().strip() or 0)
            if not all(map(math.isfinite, (camera, marker, width, height, angle, azimuth, dx, dy))):
                raise ValueError("유한한 숫자를 입력하세요.")
            if not 0 <= marker < camera or min(width,height)<=0 or not 0<=angle<90:
                raise ValueError("높이와 칸 크기, 수직 기준 각도(0° 이상 90° 미만)를 확인하세요.")
            if mode=="manual_angle":
                camera_floor_from_angle(camera_height_cm=camera,angle_from_vertical_deg=angle,
                    camera_azimuth_deg=azimuth,cell_width_cm=width,cell_height_cm=height,
                    grid_rows=self.reader.rows,grid_cols=self.reader.cols)
            geometry = dict(enabled=True, pose_source=mode, camera_height_cm=camera,
                robot_height_cm=body, use_robot_height=not self.marker_height_var.get().strip(),
                marker_height_cm=marker, angle_from_vertical_deg=angle, camera_azimuth_deg=azimuth%360,
                cell_width_cm=width, cell_height_cm=height, offset_x_cm=dx, offset_y_cm=dy)
            self._persist_geometry(geometry)
        except (OSError,ValueError) as exc:
            if show_errors:
                messagebox.showerror("로봇 중심 보정",str(exc),parent=self.root.grab_current() or self.root)
            return False
        self.geometry_status_var.set("중심 보정 대기")
        self.reset_map()
        self.status_var.set("중심 보정 설정 저장 완료 · 맵을 다시 확인하세요.")
        return True

    def _persist_geometry(self, geometry):
        updated = dict(self.config, robot_geometry_correction=geometry, robot_height_correction_file="",
                       robot_height_correction={"enabled": False})
        updated.pop("_geometry_camera_floor_xy_cells",None)
        save_json(self.config_path,{k:v for k,v in updated.items() if not k.startswith("_")})
        self.config.clear()
        self.config.update(updated)
        self.board._geometry_pose_key = None

    def disable_geometry_correction(self) -> None:
        geometry = dict(self.config.get("robot_geometry_correction") or {})
        geometry["enabled"] = False
        try:
            self._persist_geometry(geometry)
        except OSError as exc:
            messagebox.showerror("설정 저장 실패",str(exc))
            return
        self.geometry_status_var.set("중심 보정 OFF")
        self.reset_map()
        self.status_var.set("높이 보정과 맵 오프셋을 해제했습니다.")

    def disable_calibration(self):
        self.calibration = None
        self.config["auto_load_calibration"]=False
        try:
            self._save_config_without_runtime_pose()
        except OSError as exc:
            messagebox.showerror("렌즈 설정 저장 실패",str(exc))
        self.calibration_path = None
        self.calib_var.set("렌즈 보정 OFF")
        self._reset_geometry()
        self.reset_map()
        self.status_var.set("렌즈 보정 해제: 맵 좌표와 색을 다시 읽습니다.")

    def begin_corner_selection(self):
        if self.overlay is None or self._last_frame is None or getattr(self,"_input_kind","") in ("중지","재연결 중"):
            messagebox.showinfo("입력 필요", "먼저 카메라를 시작하거나 사진을 여세요.")
            return
        if hasattr(self,"map_mode") and self.map_mode.get()!="manual":
            return
        self._selecting_corners = True
        self._invalidate_state("selecting")
        self._sync_lock_button()
        self._selection_points = []
        self._selection_overlay = self.overlay.copy()
        # Corner selection must refer to the exact raw frame shown in the GUI.
        if getattr(self, "_last_preview_frame", None) is not None:
            self._last_frame = self._last_preview_frame
        self.board_var.set("맵 영역 선택 중: 관측 일시 정지")
        self.robot_var.set("4점 선택 완료 후 추적을 재개합니다.")
        self.status_var.set("좌상 → 우상 → 우하 → 좌하  /  좌클릭 추가 · 우클릭 삭제 · Esc 취소")

    def cancel_corner_selection(self):
        if not self._selecting_corners:
            return
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        if self._last_frame is not None:
            self._process_frame(self._last_frame)
        self._sync_lock_button()
        self.status_var.set("영역 선택 취소: 기존 보정으로 돌아갑니다.")

    def on_corner_click(self, event):
        if not self._selecting_corners or self._preview_transform is None:
            return
        displayed, original = self._preview_transform
        point = preview_to_frame(event.x, event.y,
            (self.camera_label.winfo_width(), self.camera_label.winfo_height()),
            displayed, original)
        if point is None:
            return
        self._selection_points.append(point)
        self._draw_points()

    def undo_corner(self, event=None):
        if self._selecting_corners and self._selection_points:
            self._selection_points.pop()
            self._draw_points()

    def _draw_points(self):
        preview = self._selection_overlay.copy()
        if len(self._selection_points)>1:
            cv2.polylines(preview,[np.int32(self._selection_points)],False,(255,0,255),2)
        for i, (x, y) in enumerate(self._selection_points):
            xy = (int(x), int(y))
            cv2.circle(preview, xy, 7, (255, 0, 255), -1)
            cv2.putText(preview, str(i+1), (xy[0]+10, xy[1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        self._set_preview(self.camera_label, preview, "camera")
        if len(self._selection_points) < 4:
            self.status_var.set(f"{len(self._selection_points)}/4점 선택. 좌클릭 추가 · 우클릭 삭제 · Esc 취소")
            return
        try:
            self.board.set_manual_polygon(self._selection_points)
        except ValueError as exc:
            self._selection_points = []
            self._set_preview(self.camera_label, self._selection_overlay, "camera")
            messagebox.showerror("영역 선택 오류", str(exc))
            return
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.reader = MapReader(self.config)
        self._reset_blue_collection()
        self._sync_lock_button()
        self._invalidate_map()
        self._process_frame(self._last_frame)
        self.status_var.set("4점 보정 완료. 실제 격자와 청록색 선이 맞는지 확인하세요. 카메라 이동 시 다시 지정하세요.")

    def use_marker_mode(self):
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self.board.clear_manual_polygon()
        self.reset_map()
        if self.config.get("board_corner_mode") == "printed_side_markers":
            self.status_var.set(
                "자동 마커 모드: 제공된 A0 PDF의 측면 ArUco 위치로 실제 5×5 경계를 계산합니다."
            )
        else:
            self.status_var.set("자동 마커 모드: 설정된 4개 마커 배치를 사용합니다.")

    def start_lens_calibration(self) -> None:
        """Release CVgame's camera and launch the guided lens calibration."""
        if (
            self._lens_calibration_process is not None
            and self._lens_calibration_process.poll() is None
        ):
            messagebox.showinfo("렌즈 보정 진행 중", "이미 렌즈 보정 창이 실행 중입니다.")
            return
        try:
            camera_index = int(self.camera_var.get())
            if camera_index < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("카메라 번호 오류", "0 이상의 카메라 번호를 입력하세요.")
            return
        if not messagebox.askokcancel(
            "렌즈 보정 시작",
            "9×7 사각형 체커보드(내부 코너 8×6), 한 칸 25 mm를 사용합니다.\n\n"
            "별도 촬영 창에서 체커보드를 화면 중앙·네 모서리·기울인 자세로 "
            "옮기면서 SPACE를 25번 누르세요.\n"
            "KKWAK Studio 카메라는 보정 중 잠시 정지하며 완료 후 자동 재개됩니다.",
        ):
            return

        calibration_dir = self.output_dir / "calibration"
        calibration_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_dir = calibration_dir / f"captures_{stamp}"
        output_path = calibration_dir / "camera_calibration.json"
        if output_path.is_file():
            backup = calibration_dir / f"camera_calibration_backup_{stamp}.json"
            try:
                shutil.copy2(output_path, backup)
            except OSError as exc:
                messagebox.showerror("기존 보정 백업 실패", str(exc))
                return

        self._lens_calibration_resume_source = camera_index
        self.stop_source(silent=True)
        command = lens_calibration_command(
            sys.executable,
            PROJECT_DIR / "Calibration" / "calibration.py",
            camera_index=camera_index,
            capture_dir=capture_dir,
            output_path=output_path,
        )
        creationflags = 0
        if os.name == "nt" and hasattr(subprocess, "CREATE_NEW_CONSOLE"):
            creationflags = int(subprocess.CREATE_NEW_CONSOLE)
        try:
            self._lens_calibration_process = subprocess.Popen(
                command,
                cwd=str(PROJECT_DIR.parent),
                creationflags=creationflags,
            )
        except OSError as exc:
            self._lens_calibration_process = None
            self.status_var.set(f"렌즈 보정 실행 실패: {exc}")
            self._open_capture(camera_index)
            messagebox.showerror("렌즈 보정 실행 실패", str(exc))
            return
        self._lens_calibration_output = output_path
        self.status_var.set(
            "렌즈 보정 진행 중: 9×7칸·25mm 체커보드를 다양한 위치에서 25장 촬영하세요."
        )
        self.root.after(500, self._poll_lens_calibration)

    def _poll_lens_calibration(self) -> None:
        process = self._lens_calibration_process
        if process is None:
            return
        return_code = process.poll()
        if return_code is None:
            self.root.after(500, self._poll_lens_calibration)
            return
        output_path = self._lens_calibration_output
        resume_source = self._lens_calibration_resume_source
        self._lens_calibration_process = None
        self._lens_calibration_output = None
        self._lens_calibration_resume_source = None
        if return_code == 0 and output_path is not None and output_path.is_file():
            try:
                self._set_calibration(output_path)
                self.config.pop("lens_file",None)
                self.config["auto_load_calibration"] = True
                self._save_config_without_runtime_pose()
                details = json.loads(output_path.read_text(encoding="utf-8"))
                rms = float(details.get("rms_reprojection_error_px", float("nan")))
                self.status_var.set(
                    f"렌즈 보정 완료·자동 적용: RMS {rms:.3f}px / {output_path.name}"
                )
                messagebox.showinfo(
                    "렌즈 보정 완료",
                    f"새 보정값을 저장하고 적용했습니다.\nRMS 재투영 오차: {rms:.3f}px",
                )
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                messagebox.showerror("보정 결과 적용 실패", str(exc))
        else:
            self.status_var.set(f"렌즈 보정이 완료되지 않았습니다. 종료 코드={return_code}")
            messagebox.showwarning(
                "렌즈 보정 미완료",
                "촬영이 취소되었거나 유효한 체커보드 사진이 부족합니다. 다시 실행해 주세요.",
            )
        if resume_source is not None:
            self._open_capture(resume_source)

    def _try_load_default_calibration(self) -> None:
        """프로젝트 옆에 calibration JSON이 있으면 자동으로 적용한다."""
        if not self.config.get("auto_load_calibration", False):
            return
        path = Path(self.config.get("lens_file") or self.output_dir / "calibration" / "camera_calibration.json")
        if not self.config.get("lens_file") and not path.is_file():
            path = PROJECT_DIR / "Calibration/current.json"
        if path.is_file():
            try:
                self._set_calibration(path)
            except Exception as exc:
                self.status_var.set(f"기본 보정 JSON 로드 실패: {exc}")

    def _set_calibration(self, path: Path) -> None:
        # 별도 모듈에서 파일을 읽고, 프레임 처리 시작 시 undistort()를 수행한다.
        self.calibration = CameraCalibration.load(str(path))
        self.calibration_path = path
        self.calib_var.set(f"렌즈 보정 ON: {path.name}")
        self._reset_geometry()  # 좌표계가 변하므로 이전 H는 절대로 재사용하지 않음.
        self.reset_map()
        self.status_var.set(f"카메라 캘리브레이션 로드 완료: {path}")

    def load_calibration(self) -> None:
        path = filedialog.askopenfilename(title="camera_calibration.json 선택",
                                          initialdir=self.output_dir / "calibration",
                                          filetypes=[("JSON", "*.json"), ("모든 파일", "*.*")])
        if path:
            try:
                self._set_calibration(Path(path))
                self.config["lens_file"]=str(Path(path).resolve())
                self.config["auto_load_calibration"]=True
                self._save_config_without_runtime_pose()
            except Exception as exc:
                messagebox.showerror("캘리브레이션 로드 실패", str(exc))

    def _reset_geometry(self) -> None:
        """카메라/영상/보정이 변경되면 옛 좌표계의 H를 반드시 무효화한다."""
        self._selecting_corners = False
        self._selection_points = []
        self._selection_overlay = None
        self._invalidate_map()
        self.board = BoardTracker(self.config)
        self._last_live_gui = -1e9
        self._visual_state = {}
        self.config.pop('_geometry_camera_floor_xy_cells',None)
        self.detector._robot_track=None
        self.robot = None
        self.rectified = None
        self.board_var.set("호모그래피: missing")
        self.robot_var.set("로봇: 검출되지 않음")
        self.rectified_label.configure(image="", text="모서리 마커 4개 필요")
        self._rectified_photo = None

    def _create_capture(self, source):
        return open_source(source)

    def _open_capture(self, source: int | str) -> None:
        """사용자가 고른 새 입력을 열 때만 맵과 좌표계를 초기화한다."""
        self.stop_source(silent=True)
        # Remember even an initially unavailable device so plugging it back in
        # resumes operation without another button press.
        self._reset_source()
        self._capture_source = source
        self._capture_failure_count = 0
        try:
            cap = self._create_capture(source)
        except (cv2.error, OSError, RuntimeError):
            cap = None
        if cap is None:
            if isinstance(source, int):
                self._schedule_camera_reconnect("camera_open_failed")
            else:
                self._capture_source = None
                messagebox.showerror("입력 열기 실패", f"동영상을 열 수 없습니다: {source}")
            return
        self.cap = cap
        self._capture_failure_count = 0
        self._input_kind="카메라" if isinstance(source,int) else "영상"
        self.status_var.set(f"영상 처리 중: {source}")
        self._schedule_tick()

    def _write_capture_failure_state(self, reason: str) -> None:
        """제어기가 stale 대신 실제 카메라 원인을 읽도록 heartbeat를 남긴다."""
        if not self.config.get("auto_export", False) or not self.reader.locked:
            return
        try:
            save_output(
                self.output_dir, self.reader, self.board, None, self.frame_index,
                self.calibration is not None, None, None,
                full_artifacts=False,
                capture_status="reconnecting",
                capture_error=reason,
                collected_blue_cells=tuple(self.collected_blue_cells),
            )
        except (OSError, ValueError) as exc:
            self.status_var.set(f"카메라 오류 및 상태 저장 실패: {exc}")

    def _schedule_camera_reconnect(self, reason: str) -> None:
        """맵 잠금은 보존하고 카메라가 돌아올 때까지 자동 재연결한다."""
        self._capture_failure_count += 1
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.robot = None
        self._invalidate_state("reconnecting")
        self._input_kind="재연결 중"
        self.robot_var.set("로봇 관측 중단")
        self._refresh_matrix()
        self._write_capture_failure_state(reason)
        if not self.config.get("auto_reconnect_camera", True) or self._capture_source is None:
            self.status_var.set(f"카메라 중지: {reason}")
            return
        delay = self._camera_reconnect_delay_ms()
        self.status_var.set(
            f"카메라 읽기 실패: {reason} / {delay}ms 후 자동 재연결 "
            f"({self._capture_failure_count}회)"
        )
        self.after_id = self.root.after(delay, self._attempt_camera_reconnect)

    def _camera_reconnect_delay_ms(self) -> int:
        """Use a bounded backoff so unplugged cameras do not busy-loop."""
        initial = max(100, int(self.config.get("camera_reconnect_ms", 1000)))
        maximum = max(initial, int(self.config.get("camera_reconnect_max_ms", 5000)))
        exponent = max(0, min(self._capture_failure_count - 1, 6))
        return min(maximum, initial * (2 ** exponent))

    def _attempt_camera_reconnect(self) -> None:
        self.after_id = None
        if self._capture_source is None:
            return
        try:
            cap = self._create_capture(self._capture_source)
        except (cv2.error, OSError, RuntimeError):
            cap = None
        if cap is None:
            self._capture_failure_count += 1
            self._write_capture_failure_state("camera_reopen_failed")
            delay = self._camera_reconnect_delay_ms()
            self.status_var.set(
                f"카메라 재연결 대기 ({self._capture_failure_count}회, {delay}ms): "
                f"USB·카메라 번호 {self._capture_source} 확인 / 연결되면 자동 재개"
            )
            self.after_id = self.root.after(delay, self._attempt_camera_reconnect)
            return
        self.cap = cap
        self._input_kind="카메라"
        coherent=getattr(self.board,'coherent',None)
        if coherent is not None:
            if self.board.manual_polygon is not None:
                # Manual geometry cannot be confirmed after a device reconnect.
                self.board.cache_invalid=True
            else:coherent.needs_full_check=True
        attempts = self._capture_failure_count
        self._capture_failure_count = 0
        self.status_var.set(f"카메라 자동 재연결 성공 ({attempts}회 시도): {self._capture_source}")
        self._schedule_tick()

    def start_camera(self) -> None:
        """카메라 번호를 정수로 해석하여 OpenCV 카메라 장치를 연다."""
        try:
            camera_num = int(self.camera_var.get())
            if camera_num < 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror("카메라 번호 오류", "0 이상의 정수를 입력하세요.")
            return
        self._open_capture(camera_num)

    def open_video(self) -> None:
        path = filedialog.askopenfilename(title="영상 파일 열기", initialdir=PROJECT_DIR,
                                          filetypes=[("영상", "*.mp4 *.avi *.mov *.mkv"),
                                                     ("모든 파일", "*.*")])
        if path:
            self._open_capture(path)

    def open_image(self) -> None:
        """사진 1장을 분석; 한국어 파일 경로에서도 사용할 수 있도록 fromfile 이용."""
        path = filedialog.askopenfilename(title="사진 파일 열기", initialdir=PROJECT_DIR,
                                          filetypes=[("이미지", "*.png *.jpg *.jpeg *.bmp"),
                                                     ("모든 파일", "*.*")])
        if not path:
            return
        self.stop_source(silent=True)
        self._reset_source()
        try:
            self._input_kind="사진"
            image_data = np.fromfile(path, dtype=np.uint8)
            frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("이미지 디코딩 실패")
            if getattr(self.board,'coherent',None) is not None:
                from collections import deque
                self.board.coherent.samples=deque(maxlen=1);self.board.coherent.bootstrap=1 # static image, no live timestamps/export
            self._process_frame(frame)
            self.status_var.set(f"사진 분석 완료: {path}")
        except Exception as exc:
            messagebox.showerror("사진 분석 오류", str(exc))

    def show_demo(self) -> None:
        """장비 없는 검증: 로봇 없는 장면으로 맵을 읽고 로봇 장면으로 전환."""
        self.stop_source(silent=True)
        if hasattr(self,"map_mode"):
            self.map_mode.set("auto")
        self._reset_source()
        self._input_kind="데모"
        try:
            no_robot = make_demo_image(self.config, robot=False)
            yes_robot = make_demo_image(self.config, robot=True)
            # 캘리브레이션은 실제 카메라 전용이므로 가상 이미지에는 적용하지 않는다.
            active_calib = self.calibration
            self.calibration = None
            try:
                if getattr(self.board,'coherent',None) is not None:
                    from collections import deque
                    self.board.coherent.samples=deque(maxlen=1);self.board.coherent.bootstrap=1 # synthetic demo only
                self._process_frame(no_robot)
                self.reader.locked = True
                self._sync_lock_button()
                self._process_frame(yes_robot)
            finally:
                self.calibration = active_calib
            self.status_var.set(f"합성 데모: {self.reader.rows}×{self.reader.cols} 행렬 생성 (좌표는 0부터 시작)")
        except Exception as exc:
            messagebox.showerror("데모 오류", str(exc))

    def _schedule_tick(self) -> None:
        """이미 예약한 콜백이 있다면 중복 예약하지 않는다."""
        if self.cap is not None and self.after_id is None:
            delay = 30
            if isinstance(getattr(self, "_capture_source", None), int) and not self._selecting_corners:
                now = time.perf_counter()
                delay = frame_delay_ms(getattr(self, "_tick_started", now), now,
                                       getattr(self, "_cv_fps", 30))
            self.after_id = self.root.after(delay, self._tick)

    def _tick(self) -> None:
        """매 GUI 이벤트 사이에 단 1프레임 처리해 창 버튼 조작을 유지한다."""
        self.after_id = None
        if self.cap is None:
            return
        if self._selecting_corners:
            self._schedule_tick()
            return
        read_started = time.perf_counter()
        self._tick_started = read_started
        if getattr(self, "_cv_profile_enabled", False) and getattr(self, "_cv_profile", None) is None:
            self._cv_profile = FrameProfile()
        try:
            ok, frame = self.cap.read()
        except (cv2.error, OSError, RuntimeError) as exc:
            self._schedule_camera_reconnect(f"frame_read_exception: {exc}")
            return
        if not ok or frame is None:
            if isinstance(self._capture_source,str):
                self.stop_source(silent=True)
                self.status_var.set("영상 종료 · 마지막 영상 유지")
                return
            self._schedule_camera_reconnect("frame_read_failed")
            return
        try:
            capture_s = time.monotonic() if isinstance(self._capture_source, int) else None
            qpc=time.perf_counter()
            previous_qpc=getattr(self,"_previous_capture_qpc",None)
            self._frame_gap_ms=(qpc-previous_qpc)*1000 if previous_qpc is not None else None
            self._previous_capture_qpc=qpc
            self._camera_capture_pair = (capture_s,qpc) if capture_s is not None else None
            self._camera_read_ms = (time.perf_counter()-read_started)*1000
            self._process_frame(frame, capture_s=capture_s)
            profile = getattr(self, "_cv_profile", None)
            if profile is not None:
                end = time.perf_counter()
                report = profile.add((end-read_started)*1000, (end-qpc)*1000)
                if report:
                    print(report, flush=True)
        except (cv2.error, ValueError, KeyError, RuntimeError) as exc:
            self._schedule_camera_reconnect(f"frame_processing_failed: {exc}")
            return
        self._schedule_tick()

    def _process_frame(self, frame: np.ndarray, *, capture_s: float | None = None) -> None:
        """세 모듈을 이용한 한 프레임 파이프라인 + 인터페이스 갱신."""
        if self._last_frame is not None and self._last_frame.shape != frame.shape:
            self._reset_geometry()
            self.reader = MapReader(self.config)
            self._reset_blue_collection()
            self._sync_lock_button()
        # VideoCapture/imdecode returns an owned array; the pipeline only reads it.
        # Static/manual previews still keep their reference to the precise frame.
        self._last_frame = frame
        self.frame_index += 1
        # Decide before rendering, not after the expensive warp/overlay work.
        live = capture_s is not None
        if self.cap is not None and hasattr(self,"_times"):
            self._times.append(time.perf_counter())
        self.board.manual_only = hasattr(self,"map_mode") and self.map_mode.get()=="manual"
        render = (not live or getattr(self, "overlay", None) is None or
                  time.perf_counter()-getattr(self, "_last_live_gui", -1e9) >=
                  1.0/getattr(self, "_cv_preview_fps", 10))
        self._visual_state = {}
        self.robot, overlay, rectified = read_one_frame(
            frame, self.detector, self.board, self.reader, None if getattr(self,"_input_kind","")=="데모" else self.calibration, self.config,
            render=render, visual_state=self._visual_state
        )
        if render:
            self.overlay, self.rectified = overlay, rectified
            self._last_preview_frame = self._last_frame
            self._last_render_index = self.frame_index
        if getattr(self,"_saved_map",None) is not None and (
            self.board.status=="missing" or self._saved_map!=self.reader.terrain):
            self._invalidate_map()
            self.reader=MapReader(self.config)
            self._reset_blue_collection()
            self.status_var.set("맵 또는 좌표계가 변경되었습니다. 확인 후 맵 읽기를 누르세요.")
            self._sync_lock_button()
        if (live and self.reader.locked and isinstance(getattr(self, "_capture_source", None), int)
                and self.board.status in ("fresh", "manual", "cached_verified")
                and self.robot and self.robot.get("detected") and self.robot.get("inside_board")):
            cell = int(self.robot["row"]), int(self.robot["col"])
            if terrain_cell_is_valid(self.reader.terrain, cell) and self.reader.terrain[cell[0]][cell[1]] == RED_OBSTACLE:
                self.panel.red_game_over(*cell)
        self._update_blue_collection()
        if self.config.get("observer_export") and capture_s is not None:
            observer_frame = {
                "schema": "kkwak-live-camera-v1", "capture_s": capture_s,
                "frame_index": self.frame_index, "grid_shape": [self.reader.rows, self.reader.cols],
                "capture_status": "ok", "map_locked": bool(self.reader.locked),
                "homography_status": self.board.status,
                "board_cache": getattr(self.board,"cache_info",{}),
                "matrix": self.reader.terrain, "robot": self.robot,
                "tracking_quality": getattr(self.detector,"tracking_info",{}),
                "collected_blue_cells":[list(c) for c in sorted(self.collected_blue_cells)],
                "producer_timing": {"read_ms":getattr(self,"_camera_read_ms",None),
                    "processing_ms":max(0.,(time.perf_counter()-(self._camera_capture_pair[1] if getattr(self,"_camera_capture_pair",None) else time.perf_counter()))*1000),
                    "previous_gui_ms":getattr(self,"_previous_gui_ms",None),
                    "frame_gap_ms":getattr(self,"_frame_gap_ms",None),
                    "preview_rendered":render,"cv_threads":cv2.getNumThreads(),
                    "target_fps":getattr(self,"_cv_fps",30)},
            }
            pair=getattr(self,"_camera_capture_pair",None)
            if pair is not None and pair[0]==capture_s:
                observer_frame["capture_qpc_s"]=pair[1]
            path = self.output_dir / "observer_state.json"
            try:
                save_runtime_json(path, observer_frame)
            except (OSError, ValueError) as exc:
                self.status_var.set(f"관측값 저장 실패: {exc}")
        # Runtime export is deliberately JSON-only.  Writing PNG/CSV every ten
        # frames used to block Tk/OpenCV long enough to look like a camera
        # disconnect, especially inside OneDrive.  Missing robot/board data is
        # still exported as a heartbeat so the controller can name the cause
        # and remain stopped until valid tracking returns.
        if (
            self.config.get("auto_export", False)
            and capture_s is not None
            and self.reader.locked
            and self.frame_index % int(self.config.get("auto_export_interval_frames", 5)) == 0
        ):
            try:
                save_output(
                    self.output_dir, self.reader, self.board, self.robot,
                    self.frame_index, self.calibration is not None,
                    self.overlay, self.rectified,
                    full_artifacts=False,
                    capture_status="ok",
                    collected_blue_cells=tuple(self.collected_blue_cells),
                )
            except (OSError, ValueError) as exc:
                self.status_var.set(f"상태 JSON 저장 지연: {exc}")

        gui_start=time.perf_counter()
        if not render:
            return  # capture/detection/export were not throttled
        self._last_live_gui=gui_start
        self._set_preview(self.camera_label, self.overlay, "camera")
        if self.rectified is not None:
            self._set_preview(self.rectified_label, self.rectified, "rectified")
        else:
            msg="카메라/맵 이동 감지: 마커 재보정 필요" if getattr(self.board,"cache_invalid",False) else "모서리 마커 4개 필요"
            if self.board.manual_only and self.board.manual_polygon is None:
                msg="맵 영역 4점 지정 필요"
            self.rectified_label.configure(image="", text=msg)
            self._rectified_photo = None
        quality=getattr(self.board,'cache_info',{})
        names={'fresh':'정상','cached_verified':'고정 좌표계 유지','manual':'수동 보정','missing':'재보정 필요','cached':'이전 좌표계'}
        text=names.get(self.board.status,self.board.status)
        if quality.get('reason')=='collecting_stable_frames':text=f"안정 프레임 {quality.get('bootstrap_count',0)}/{quality.get('bootstrap_required',3)}"
        if quality.get('reason')=='all_markers_hidden_timeout':text='마커 전체 가림 시간 초과'
        if quality.get('reason')=='reconnect_waiting_full_markers':text='재연결 후 마커 4개 확인 대기' 
        if quality.get('rms_px') is not None:text+=f" | RMS {quality['rms_px']:.2f}px"
        self.board_var.set(f"호모그래피: {text} | 맵: {'잠금' if self.reader.locked else '읽는 중'}")
        geometry = self.config.get("robot_geometry_correction") or {}
        correction = self.config.get("robot_height_correction") or {}
        if hasattr(self, "geometry_status_var"):
            if not geometry.get("enabled", False):
                self.geometry_status_var.set("중심보정 OFF")
            elif correction.get("enabled", False) and correction.get("mode") == "geometry":
                if correction.get("pose_source") == "manual_angle":
                    angle = float(correction.get("angle_from_vertical_deg", 0.0))
                    azimuth = float(correction.get("camera_azimuth_deg", 0.0))
                    self.geometry_status_var.set(
                        f"각도·높이 보정 ON | 수직 {angle:.1f}° | 방향 {azimuth:.1f}°"
                    )
                else:
                    estimated = float(correction.get("estimated_camera_height_cm", 0.0))
                    self.geometry_status_var.set(
                        f"중심보정 ON | 자세추정 높이 {estimated:.1f} cm"
                    )
            elif self.calibration is None:
                self.geometry_status_var.set("중심보정 대기: 렌즈 보정 필요")
            elif self.board.status == "missing":
                self.geometry_status_var.set("중심보정 대기: 맵 경계 필요")
            else:
                self.geometry_status_var.set("중심보정 자세 계산 중")
        if self.robot is None:
            self.robot_var.set("로봇 ArUco: 미검출")
        elif not self.robot["inside_board"]:
            self.robot_var.set("로봇 ArUco: 검출됨 (맵 범위 밖)")
        else:
            raw_text = ""
            if self.robot.get("height_correction_applied"):
                raw_text = (
                    f" | raw=({self.robot['x_cells_uncorrected']:.2f},"
                    f"{self.robot['y_cells_uncorrected']:.2f})"
                )
            self.robot_var.set(
                f"로봇 (row={self.robot['row']}, col={self.robot['col']})  "
                f"방향={self.robot['heading_deg_clockwise_from_up']:.1f}°{raw_text}"
            )
        self._refresh_matrix()
        self._previous_gui_ms=(time.perf_counter()-gui_start)*1000

    def _set_preview(self, label: tk.Label, bgr: np.ndarray, kind: str) -> None:
        """BGR 영상 -> RGB -> Pillow -> Tk.PhotoImage, 레이아웃에 맞게 축소."""
        limit = (535, 420) if kind == "camera" else (420, 420)
        # Keep status/controls visible at smaller window heights. Tk may report 1px
        # before first layout; the default is intentionally modest in that case.
        actual=(label.winfo_width(),label.winfo_height())
        if min(actual)>80:limit=(min(limit[0],max(80,actual[0]-8)),min(limit[1],max(80,actual[1]-8)))
        if self.config.get("observer_export") or isinstance(getattr(self, "_capture_source", None), int):
            h, w = bgr.shape[:2]
            scale = min(1., limit[0]/w, limit[1]/h)
            small = cv2.resize(bgr, (max(1, round(w*scale)), max(1, round(h*scale))),
                               interpolation=cv2.INTER_AREA) if scale < 1. else bgr
            image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        else:
            image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            image.thumbnail(limit, Image.Resampling.LANCZOS)
        if kind == "camera":
            self._preview_transform = ((image.width, image.height), (bgr.shape[1], bgr.shape[0]))
        photo = ImageTk.PhotoImage(image)
        label.configure(image=photo, text="")
        if kind == "camera":
            self._camera_photo = photo
        else:
            self._rectified_photo = photo

    def _refresh_matrix(self) -> None:
        """25개 셀의 실제 코드와 로봇이 밟은 칸을 동시에 표현한다."""
        robot_cell = ((self.robot["row"], self.robot["col"])
                      if self.robot is not None and self.robot.get("inside_board") else None)
        signature = (id(self.reader), tuple(tuple(row) for row in self.reader.terrain),
                     tuple(sorted(getattr(self, "collected_blue_cells", set()))), robot_cell)
        if signature == getattr(self, "_matrix_signature", None):
            return
        self._matrix_signature = signature
        for row in range(self.reader.rows):
            for col in range(self.reader.cols):
                value = self.reader.terrain[row][col]
                blue_collected = (row, col) in getattr(self, "collected_blue_cells", set())
                robot_here = (
                    self.robot is not None and self.robot["inside_board"]
                    and self.robot["row"] == row and self.robot["col"] == col
                )
                fill,ink=self.palette[value]
                self.matrix_values[row,col].configure(text=str(value),
                    bg="#ffe38a" if robot_here else "#ffffff",
                    fg="#513600" if robot_here else "#213a51" if value in (0,2) else fill if value>0 else ink)
                self.cells[row][col].configure(
                    text=f"{value}" + (" ✓" if blue_collected else "") + ("  R" if robot_here else ""),
                    bg="#244A86" if blue_collected else fill,fg=ink,
                    relief="flat",bd=0,highlightthickness=3 if robot_here else 1,
                    highlightbackground="#f1b718" if robot_here else "#cbd8e4" if value==2 else fill)
        total_blue = sum(value == BLUE_COIN for row in self.reader.terrain for value in row)
        collected = len(getattr(self, "collected_blue_cells", set()))
        if hasattr(self, "collection_var"):
            self.collection_var.set(
                f"파랑 수집: {collected} / {total_blue}  |  남은 파랑: {max(0, total_blue-collected)}"
            )
        progress=100*collected/total_blue if total_blue else 0
        for label,value in zip(self.scores,(total_blue,collected,max(0,total_blue-collected),f"{progress:.1f}%")):
            label.configure(text=str(value))

    def change_mode(self):
        self._reset_geometry()
        if self._input_kind in ("데모","사진") and getattr(self.board,"coherent",None) is not None:
            self.board.coherent.samples=deque(maxlen=1)
            self.board.coherent.bootstrap=1
        self.reset_map()
        self.status_var.set("자동 마커 검출" if self.map_mode.get()=="auto" else "수동 모드 · 맵 영역 4점 지정 필요")

    def _invalidate_map(self, force=False):
        if not hasattr(self,"output_dir"):
            return
        if force or self._saved_map is not None:
            try:
                (self.output_dir / "map.json").unlink(missing_ok=True)
            except OSError as exc:
                messagebox.showerror("맵 무효화 실패",str(exc))
            self._invalidate_state("map_reset")
        self._saved_map=None

    def _invalidate_state(self, reason):
        if not hasattr(self,"output_dir"):
            return
        for name in ("state.json","observer_state.json"):
            path=self.output_dir/name
            if path.is_file():
                try:
                    save_json(path,dict(robot=None,map_locked=False,matrix=None,capture_status=reason,
                                        frame_index=self.frame_index))
                except OSError as exc:
                    self.status_var.set(f"상태 무효화 실패 · {exc}")

    def _sync_lock_button(self):
        if not hasattr(self,"read_button"):
            return
        busy=self.reader.locked or self._selecting_corners
        self.read_button.configure(state="disabled" if busy else "normal")
        self.lock_button.configure(state="disabled" if busy or self._saved_map is None else "normal")
        self.corner_button.configure(state="normal" if self.map_mode.get()=="manual" and not busy else "disabled")

    def _map_ready(self):
        return (not self._selecting_corners and self.board.last_H is not None
                and self.board.status in ("fresh","manual","cached_verified")
                and not getattr(self.board,"cache_invalid",False)
                and all(v in (1,2,3,4) for row in self.reader.terrain for v in row))

    def read_map(self):
        if self.reader.locked or self._input_kind in ("중지","재연결 중") or not self._map_ready():
            self.status_var.set("맵 경계와 모든 칸의 색상이 확인되어야 저장할 수 있습니다.")
            return False
        if self.reader.rows == self.reader.cols == 5:
            goals = [f"({r+1},{c+1})" for r, row in enumerate(self.reader.terrain)
                     for c, value in enumerate(row) if value == GREEN_GOAL]
            if len(goals) != 1:
                self.status_var.set(
                    f"초록 목표 {len(goals)}칸 · 로봇을 치우고 목표가 1칸일 때 다시 읽으세요. "
                    + " ".join(goals[:4]))
                return False
        try:
            self._saved_map = save_map_snapshot(self.output_dir,self.reader,self.map_mode.get())
        except OSError as exc:
            self.status_var.set(f"맵 저장 실패 · {exc}")
            return False
        self._sync_lock_button()
        self.status_var.set("output/map.json 저장 완료 · 맵 잠금을 누른 뒤 로봇을 놓으세요.")
        return True

    def lock_map(self):
        if self._input_kind in ("중지","재연결 중") or not self._map_ready() or self._saved_map!=self.reader.terrain:
            self.status_var.set("현재 맵을 먼저 읽어 주세요.")
            return
        self.reader.locked=True
        self._sync_lock_button()
        self._refresh_matrix()
        self.board_var.set("맵 잠금 · 로봇 추적")
        self.status_var.set("맵 잠금 완료 · 새 맵은 초기화 후 읽으세요.")

    def reset_map(self):
        self._selecting_corners=False
        self._selection_points=[]
        self._selection_overlay=None
        self._invalidate_map(force=True)
        self.reader=MapReader(self.config)
        self._reset_blue_collection()
        self._sync_lock_button()
        self._refresh_matrix()
        if self._last_frame is not None and getattr(self,"_input_kind","") not in ("중지","재연결 중"):
            self._process_frame(self._last_frame)
        else:
            self.board_var.set("맵 미리보기 대기")
        self.status_var.set("저장 맵과 점수 초기화 완료 · 현재 영상은 미리보기입니다.")

    def save_results(self) -> None:
        """UI에 보이는 맵/위치/영상 이미지와 CSV, JSON을 한 번에 저장한다."""
        if self._selecting_corners:
            messagebox.showinfo("영역 선택 중", "4점 선택을 완료하거나 취소한 뒤 저장하세요.")
            return
        if self.frame_index < 0:
            messagebox.showinfo("저장할 데이터 없음", "먼저 사진/영상/데모를 실행하세요.")
            return
        try:
            overlay, rectified = self.overlay, self.rectified
            visual = getattr(self, "_visual_state", {})
            if visual and getattr(self, "_last_render_index", None) != self.frame_index:
                corrected, H = visual["corrected"], visual["H"]
                overlay = draw_overlay(corrected, visual["markers"], self.board, self.robot, self.config)
                rectified = None
                if H is not None:
                    warped = visual["rectified_image"]
                    if warped is None:
                        warped = self.board.warp(corrected, H)
                    rectified = draw_rectified(warped, self.reader, self.robot, self.config)
            save_output(self.output_dir / "debug", self.reader, self.board, self.robot,
                        self.frame_index, self.calibration is not None,
                        overlay, rectified,
                        collected_blue_cells=tuple(self.collected_blue_cells))
            self.status_var.set("결과 저장 완료 · 1_Vision/output/debug/")
        except Exception as exc:
            messagebox.showerror("파일 저장 실패", str(exc))

    def stop_source(self, silent: bool = False) -> None:
        if getattr(self,"panel",None): self.panel.stop()
        """카메라 자원을 반환하고, 이미 예약한 GUI 반복 호출을 취소한다."""
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._capture_source = None
        self._capture_failure_count = 0
        if hasattr(self,"_times"):
            self._times.clear()
            self._input_kind="중지"
            self._last_frame=None
            self._last_preview_frame=None
            self._selecting_corners=False
            self._selection_points=[]
            self._selection_overlay=None
            self._sync_lock_button()
            if self.frame_index>=0:
                self._invalidate_state("stopped")
            self.robot=None
            self.robot_var.set("입력 중지")
            self._refresh_matrix()
        if not silent:
            self.status_var.set("입력 중지 (현재 행렬은 유지)")

    def _on_close(self) -> None:
        if self.panel.busy():
            self.panel.closing = True
            self.panel.stop()
            return
        self.root.after_cancel(self._status_timer)
        if (
            self._lens_calibration_process is not None
            and self._lens_calibration_process.poll() is None
        ):
            self._lens_calibration_process.terminate()
        self.stop_source(silent=True)
        self.root.destroy()


def main() -> None:
    """최상위 실행 진입점. 모듈을 import하는 것만으로 창이 뜨지 않게 분리한다."""
    parser = argparse.ArgumentParser(description="KKWAK Studio")
    parser.add_argument("--config", default=None, help="설정 JSON (기본은 config.json 자동 인식)")
    parser.add_argument("--camera", type=int, default=0, help="기본 USB 카메라 번호")
    parser.add_argument("--demo", action="store_true", help="실제 장비 없이 합성 이미지 테스트")
    parser.add_argument(
        "--auto-export",
        action="store_true",
        help="잠긴 유효 맵과 로봇 상태를 output/state.json에 주기적으로 저장",
    )
    parser.add_argument("--observer-export", action="store_true",
                        help="Export time-stamped live USB camera frames for Observer.")
    parser.add_argument("--rows", type=int, default=5, help="행 수 (기본 5)")
    parser.add_argument("--cols", type=int, default=5, help="열 수 (기본 5)")
    args = parser.parse_args()
    if args.rows < 1 or args.cols < 1:
        parser.error("행과 열은 1 이상이어야 합니다.")
    config_file = args.config
    if config_file is None and (PROJECT_DIR / "config.json").is_file():
        config_file = str(PROJECT_DIR / "config.json")
    if config_file is None and (PROJECT_DIR / "config.example.json").is_file():
        config = read_config(str(PROJECT_DIR / "config.example.json"))
    else:
        config = read_config(config_file)
    # 명령행 크기를 설정 파일보다 우선한다.
    config.update(
        grid_rows=args.rows,
        grid_cols=args.cols,
        auto_export=args.auto_export,
        observer_export=args.observer_export,
        auto_export_interval_frames=2,
    )
    load_configured_height_correction(config, PROJECT_DIR)
    threads = configure_opencv(cv2)
    print(f"KKWAK Studio revision: R4.0-stable-geometry | OpenCV threads={threads} | "
          f"camera cap={env_int('KKWAK_CV_FPS',30,15,60)} FPS | "
          f"preview={env_int('KKWAK_CV_PREVIEW_FPS',10,5,30)} FPS", flush=True)
    if sys.platform=="win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("KKWAK.Studio")
    root = tk.Tk()
    app = CvGameApp(root, config, camera_index=args.camera, config_path=config_file)
    if args.demo:
        root.after(150, app.show_demo)  # GUI가 준비된 뒤 테스트 이미지 처리
    root.mainloop()


if __name__ == "__main__":
    main()
