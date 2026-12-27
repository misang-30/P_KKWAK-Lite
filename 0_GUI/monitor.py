"""Read-only KKWAK monitor. No camera, model or motion interface."""
import argparse
import base64
import io
import json
import math
import time
from pathlib import Path

from PIL import Image

DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "1_Vision/output/live"
COLORS = {-1: "#8c99a6", 0: "#364457", 1: "#da5655", 2: "#eaf0f6",
          3: "#27ab7b", 4: "#3f78d6"}
INK, MUTED, PAPER = "#14273d", "#516379", "#f5f7fb"


def read_snapshot(folder):
    data = json.loads((folder / "monitor.json").read_text(encoding="utf8"))
    if data.get("schema") != "kkwak-vision-v1":
        raise ValueError("지원하지 않는 데이터 형식")
    if data["capture_status"] != "ok":
        return data, None
    rows, cols = data["grid_shape"]
    if not (rows > 0 and cols > 0 and len(data["matrix"]) == rows and
            all(len(row) == cols for row in data["matrix"])):
        raise ValueError("맵 크기 불일치")
    with Image.open(io.BytesIO(base64.b64decode(data.pop("jpeg")))) as im:
        return data, im.convert("RGB")


def status(data, now):
    if data is None:
        return "VISION 대기"
    if data["capture_status"] != "ok":
        return {"starting": "입력 준비 중", "stopped": "입력 중지", "ended": "영상 종료",
                "error": "입력 오류", "disabled": "미리보기 꺼짐"}.get(data["capture_status"], "입력 대기")
    if data["source"] == "demo":
        return "DEMO  ·  정지 화면"
    age = now - data["capture_s"]
    if not 0 <= age <= 1.0:
        return "수신 지연"
    return "CAMERA" if data["source"] == "camera" else "VIDEO"


def show(root, folder):
    import tkinter as tk
    from PIL import ImageTk
    root.title("KKWAK Studio · Vision Monitor")
    icons = Path(__file__).resolve().parent / "assets"
    if root.tk.call("tk","windowingsystem")=="win32":
        root.iconbitmap(default=str(icons / "microduck.ico"))
    else:
        root.iconphoto(True,tk.PhotoImage(file=str(icons / "microduck.png")))
    root.geometry("1100x700")
    root.minsize(820, 560)
    c = tk.Canvas(root, bg=PAPER, highlightthickness=0)
    c.pack(fill="both", expand=True)

    def text(x, y, value, size=11, color=INK, bold=False, anchor="w"):
        c.create_text(x, y, text=value, fill=color, anchor=anchor,
                      font=("Malgun Gothic", -size, "bold" if bold else "normal"))

    def paint(data, image, mode):
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        c.create_rectangle(0, 0, w, 70, fill=INK, outline="")
        text(26, 34, "KKWAK Studio    /    VISION", 22, "white", True)
        valid = mode in ("CAMERA", "VIDEO", "DEMO  ·  정지 화면")
        text(w-26, 34, "●   " + mode, 16, "#79e2c5" if valid else "#ffd18d", True, "e")
        if not valid:
            c.photo = None
            text(w/2, h/2-28, mode, 25, INK, True, "center")
            text(w/2, h/2+18, "Vision의 새 관측값을 기다리고 있습니다.", 16, MUTED, anchor="center")
            text(w/2, h/2+58, "python 1_Vision/main.py --demo", 15, MUTED, anchor="center")
            return
        split = round(w * .565)
        top, bottom = 132, h - 145
        text(26, 103, "카메라 영상", 18, INK, True)
        text(split-20, 103, f"FRAME   {data['frame_index']:06d}", 14, MUTED, anchor="e")
        c.create_rectangle(24, top, split-20, bottom, fill="#101b2a", outline="")
        thumb = image.copy()
        thumb.thumbnail((max(1, split-44), max(1, bottom-top)), Image.Resampling.BILINEAR)
        c.photo = ImageTk.PhotoImage(thumb)
        c.create_image((split+4)/2, (top+bottom)/2, image=c.photo)
        rows, cols = data["grid_shape"]
        cell = min((w-split-50)/cols, (bottom-top)/rows)
        x0, y0 = (w+split-cols*cell)/2, (top+bottom-rows*cell)/2
        text(split+16, 103, f"게임판   {rows} × {cols}", 18, INK, True)
        lock = "잠금" if data["map_locked"] else "인식 중"
        if not data["map_valid"]:
            lock = "맵 확인 필요"
        text(w-26, 103, lock, 16, "#047857" if data["map_valid"] else "#ae490b", True, "e")
        for i, row in enumerate(data["matrix"]):
            for j, code in enumerate(row):
                x, y = x0+j*cell, y0+i*cell
                c.create_rectangle(x+2,y+2,x+cell-2,y+cell-2,fill=COLORS.get(code,COLORS[-1]),outline="")
                text(x+8, y+14, str(code) if code >= 0 else "?", 13,
                     INK if code == 2 else "white", True)
        pose = data["robot"] if data["pose_valid"] else None
        values = ["추적 대기", "—", "—"]
        if pose:
            px, py = pose["x_cells"], pose["y_cells"]
            angle = pose["heading_deg_clockwise_from_up"]
            values = [f"({pose['row']}, {pose['col']})", f"{px:.2f}  /  {py:.2f}", f"{angle:.1f}°"]
            x, y, r = x0+cell*px, y0+cell*py, .27*cell
            c.create_oval(x-r,y-r,x+r,y+r,fill=INK,outline="white",width=2)
            dx, dy = math.sin(math.radians(angle)), -math.cos(math.radians(angle))
            c.create_line(x-dx*r*.6,y-dy*r*.6,x+dx*r*.8,y+dy*r*.8,
                          fill="#82ffe1",width=3,arrow=tk.LAST,arrowshape=(9,11,5))
        for i,(label,value) in enumerate(zip(["현재 칸  (행, 열)", "위치  X / Y  (칸)", "방향  ↑ 0°", "좌표 변환"], values+[data["homography_status"]])):
            x=26+i*(w-52)/4
            text(x,h-103,label,14,MUTED)
            text(x,h-67,value,20,INK,True)
        text(26,h-23,"1 장애물     2 경로     3 목표     4 수집 대상     0 꺼짐     ? 미분류",13,MUTED)
        text(w-26,h-23,"READ ONLY",13,MUTED,True,"e")

    data = image = last = stamp = None
    def tick():
        nonlocal data, image, last, stamp
        try:
            info = (folder / "monitor.json").stat()
            current = (info.st_mtime_ns, info.st_size)
            if current != stamp:
                data, image = read_snapshot(folder)
                stamp = current
            mode = status(data, time.perf_counter())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            data = image = stamp = None
            mode = "VISION 대기"
        key = (stamp, mode, c.winfo_width(), c.winfo_height())
        if key != last:
            paint(data, image, mode)
            last = key
        root.after(90, tick)
    root.after(50, tick)


def main():
    parser = argparse.ArgumentParser(description="Read-only Vision monitor")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--check", action="store_true", help="Decode one snapshot without a window")
    args = parser.parse_args()
    if args.check:
        d, image = read_snapshot(args.input)
        print(status(d, time.perf_counter()), image.size if image else "-", d.get("robot"))
        return
    from runtime_support import configure_tk_paths
    configure_tk_paths()
    import tkinter as tk
    root = tk.Tk()
    show(root, args.input)
    root.mainloop()


if __name__ == "__main__":
    main()
