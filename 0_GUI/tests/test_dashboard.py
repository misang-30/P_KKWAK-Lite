import sys
import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import main as gui
import vision_core as core
import numpy as np


def widgets(w):
    for item in w.winfo_children():
        yield item
        yield from widgets(item)


def click(root, text):
    next(w for w in widgets(root) if w.winfo_class() in ("TButton","TRadiobutton")
         and w.cget("text")==text).invoke()


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
        root=gui.tk.Tk()
        self.errors=[]
        root.report_callback_exception=lambda *args:self.errors.append(args[1])
        self.a=gui.CvGameApp(root,gui.read_config(None),config_path=self.path/"settings.json")
        self.a.output_dir=self.path/"output"
        self.addCleanup(self.a._on_close)
        root.geometry("1200x720")
        root.update()

    def tearDown(self):
        self.assertFalse(self.errors)

    def test_link_choice(self):
        a=self.a
        for mode in ["Wi-Fi","USB"]:
            click(a.root,"통신 설정")
            win=a.root.grab_current()
            click(win,mode)
            entries=[w for w in widgets(win) if w.winfo_class()=="TEntry"]
            self.assertEqual(entries[0].instate(["disabled"]),mode=="Wi-Fi")
            if mode=="USB":
                entries[0].insert(0,"COM7")
            else:
                entries[3].delete(0,"end")
                entries[3].insert(0,"70000")
                click(win,"저장")
                self.assertTrue(win.winfo_exists())
                entries[3].delete(0,"end")
                entries[3].insert(0,"42120")
            click(win,"저장")
            saved=gui.read_config(a.config_path)["communication"]
            self.assertEqual(saved["mode"],mode)
        self.assertEqual(saved["port"],"COM7")

    def test_map_buttons(self):
        a=self.a
        self.assertFalse(a.read_map())
        for i in range(6):
            a._process_frame(gui.make_demo_image(a.config,False))
        click(a.root,"맵 읽기")
        path=a.output_dir/"map.json"
        before=path.read_bytes()
        self.assertEqual(json.loads(before)["matrix"],a.reader.terrain)
        click(a.root,"맵 잠금")
        self.assertTrue(a.reader.locked)
        a._process_frame(gui.make_demo_image(a.config,True))
        self.assertTrue(a.robot["inside_board"])
        a.tabs.select(1)
        a.root.update()
        self.assertTrue(a.matrix_text.winfo_ismapped())
        click(a.root,"결과 저장")
        self.assertTrue((a.output_dir/"debug"/"state.json").exists())
        self.assertEqual(path.read_bytes(),before)
        a.tabs.select(0)
        a.root.update()
        self.assertFalse(a.matrix_text.winfo_ismapped())
        click(a.root,"맵 초기화")
        self.assertFalse(path.exists())
        self.assertFalse(a.reader.locked)
        self.assertIsNone(a._saved_map)

    def test_manual(self):
        a=self.a
        a.show_demo()
        a.root.update()
        self.assertTrue(a.corner_button.instate(["disabled"]))
        click(a.root,"수동")
        self.assertIsNone(a.board.last_H)
        self.assertIsNone(a.robot)
        a.root.update()
        a.corner_button.invoke()
        w,h=a.camera_label.winfo_width(),a.camera_label.winfo_height()
        def point(x,y):
            a.on_corner_click(SimpleNamespace(x=int(w*x),y=int(h*y)))
        point(.3,.3)
        a.camera_label.event_generate("<Button-3>",x=12,y=12)
        self.assertEqual(len(a._selection_points),0)
        for x,y in [(.25,.25),(.75,.25),(.75,.75),(.25,.75)]:
            point(x,y)
        self.assertEqual(a.board.status,"manual")
        click(a.root,"자동")
        self.assertIsNone(a.board.manual_polygon)
        self.assertIsNotNone(a.board.last_H)

    def test_offsets(self):
        a=self.a
        a.edit_robot_height()
        a.camera_height_var.set("145")
        a.robot_height_var.set("18")
        a.marker_height_var.set("")
        a.offset_x.set("7")
        a.offset_y.set("-3.5")
        click(a.root.grab_current(),"각도·높이 보정 적용")
        cfg=gui.read_config(a.config_path)
        self.assertEqual(cfg["robot_geometry_correction"]["marker_height_cm"],18)
        for k in range(4):
            q=np.roll(np.float32([[210,210],[270,210],[270,270],[210,270]]),k,axis=0)
            markers={cfg["robot_marker_id"]:q}
            base=core.locate_robot(markers,np.eye(3),gui.read_config(None))
            pose=core.locate_robot(markers,np.eye(3),cfg)
            self.assertAlmostEqual(pose["x_cells"]-base["x_cells"],.5)
            self.assertAlmostEqual(pose["y_cells"]-base["y_cells"],-.25)
        a.marker_height_var.set("20")
        self.assertTrue(a.apply_geometry_settings(show_errors=False))
        self.assertEqual(gui.read_config(a.config_path)["robot_geometry_correction"]["marker_height_cm"],20)

    def test_score(self):
        a=self.a
        a.show_demo()
        cell=next((r,c) for r,row in enumerate(a.reader.terrain) for c,v in enumerate(row) if v==4)
        a.robot.update(row=cell[0],col=cell[1])
        for i in range(10):
            a._update_blue_collection()
        a._refresh_matrix()
        self.assertEqual(len(a.collected_blue_cells),1)
        self.assertEqual(str(a.scores[1].cget("text")),"1")
        self.assertEqual(str(a.scores[3].cget("text")),"33.3%")

    def test_webcam_sequence(self):
        a=self.a
        frame=gui.make_demo_image(a.config,False)
        cap=SimpleNamespace(read=lambda:(True,frame),release=lambda:None)
        with patch.object(a,"_create_capture",return_value=cap),patch.object(a,"_schedule_tick"):
            click(a.root,"카메라 연결")
            for _ in range(15):
                a._tick()
            self.assertTrue(a.read_map())
            a.lock_map()
            a.tabs.select(1)
            frame=gui.make_demo_image(a.config,True)
            a._tick()
            self.assertIsNotNone(a.robot)
            a.tabs.select(0)
            click(a.root,"카메라 중지")
            self.assertIsNone(a.cap)
            self.assertIsNone(a.robot)

    def test_runtime_gate(self):
        p = self.a.panel
        with patch("runtime_panel.subprocess.Popen") as run:
            p.start("--live")
            p.start("--shadow")
            p.start("--check-link")
            run.assert_not_called()
        self.assertFalse(p.busy())
