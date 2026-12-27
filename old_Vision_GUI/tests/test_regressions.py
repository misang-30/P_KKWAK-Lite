import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'Dashboard'))
import cv2
import numpy as np
import main as gui
from board_setup import preview_to_frame, validate_quad, order_marker_ids
from homography import BoardTracker, perspective_point
from runtime_support import configure_tk_paths


class Widget:
    def __init__(self): self.value = None
    def configure(self, **kwargs): self.value = kwargs
    def set(self, value): self.value = value
    def winfo_width(self): return 600
    def winfo_height(self): return 600


def app_without_display():
    a = gui.CvGameApp.__new__(gui.CvGameApp)
    a.config = gui.read_config(None)
    a.config.update(grid_rows=5, grid_cols=5)
    a.config_path = ROOT/'config.json'
    a.detector = gui.MarkerDetector(a.config['aruco_dictionary'])
    a.board = BoardTracker(a.config)
    a.reader = gui.MapReader(a.config)
    a.calibration = a.calibration_path = None
    a.cap = a.after_id = None
    a.frame_index = -1
    a.robot = a.overlay = a.rectified = a._last_frame = None
    a._preview_transform = None
    a._selecting_corners = False
    a._selection_points = []
    a._selection_overlay = None
    a._camera_photo = a._rectified_photo = None
    for name in ['status_var', 'calib_var', 'board_var', 'robot_var', 'rectified_label', 'lock_button', 'camera_label']:
        setattr(a, name, Widget())
    a._set_preview = lambda *args: None
    a._refresh_matrix = lambda: None
    a._schedule_tick = lambda: None
    return a


class RegressionTests(unittest.TestCase):
    def test_direct_entry_uses_5x5_config(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'old_config.json'
            p.write_text(json.dumps({'grid_rows':5,'grid_cols':5}))
            root = SimpleNamespace(mainloop=lambda:None)
            with patch.object(sys,'argv',['main.py','--config',str(p)]), patch.object(gui.tk,'Tk',return_value=root), patch.object(gui,'CvGameApp') as app:
                gui.main()
            cfg = app.call_args.args[1]
            self.assertEqual((cfg['grid_rows'],cfg['grid_cols']), (5,5))

    def test_5x5_pipeline_and_saved_shape(self):
        config = gui.read_config(None)
        self.assertEqual((config['grid_rows'], config['grid_cols']), (5,5))
        detector = gui.MarkerDetector(config['aruco_dictionary'])
        board = BoardTracker(config)
        reader = gui.MapReader(config)
        robot, overlay, rect = gui.read_one_frame(gui.make_demo_image(config, False), detector, board, reader, None, config)
        self.assertEqual(board.status, 'fresh')
        self.assertEqual(rect.shape[:2], (600,600))
        self.assertEqual(np.asarray(reader.terrain).shape, (5,5))
        self.assertNotIn(gui.UNKNOWN, np.asarray(reader.terrain))
        reader.locked = True
        robot, overlay, rect = gui.read_one_frame(gui.make_demo_image(config, True), detector, board, reader, None, config)
        self.assertTrue(robot['inside_board'])
        self.assertEqual((robot['row'],robot['col']), (2,1))
        with tempfile.TemporaryDirectory() as td:
            state = gui.save_output(Path(td),reader,board,robot,0,False,overlay,rect)
            self.assertEqual(state['grid_shape'], [5,5])
            import json
            self.assertEqual(json.loads((Path(td)/'map.json').read_text())['grid_shape'],[5,5])

    def test_demo_to_camera_clears_locked_map(self):
        a = app_without_display()
        a.show_demo()
        self.assertTrue(a.reader.locked)
        self.assertIn(gui.BLUE_COIN, np.asarray(a.reader.terrain))
        cap = SimpleNamespace(isOpened=lambda: True, release=lambda: None)
        with patch.object(gui.cv2, 'VideoCapture', return_value=cap):
            a._open_capture(0)
        self.assertFalse(a.reader.locked)
        self.assertTrue(np.all(np.asarray(a.reader.terrain) == gui.UNKNOWN))
        self.assertIsNone(a.board.last_H)
        self.assertIsNone(a.robot)
        self.assertEqual(a.frame_index, -1)

    def test_initial_camera_open_failure_enters_auto_reconnect(self):
        a = app_without_display()
        scheduled = []
        a.root = SimpleNamespace(
            after=lambda delay, callback: scheduled.append((delay, callback)) or "retry-1",
            after_cancel=lambda _value: None,
        )
        a._write_capture_failure_state = lambda _reason: None
        with patch.object(a, "_create_capture", return_value=None):
            a._open_capture(0)
        self.assertEqual(a._capture_source, 0)
        self.assertEqual(a._capture_failure_count, 1)
        self.assertEqual(a.after_id, "retry-1")
        self.assertEqual(scheduled[0][0], 1000)

    def test_camera_reconnect_backoff_is_bounded(self):
        a = app_without_display()
        a.config.update(camera_reconnect_ms=250, camera_reconnect_max_ms=2000)
        a._capture_failure_count = 1
        self.assertEqual(a._camera_reconnect_delay_ms(), 250)
        a._capture_failure_count = 4
        self.assertEqual(a._camera_reconnect_delay_ms(), 2000)
        a._capture_failure_count = 20
        self.assertEqual(a._camera_reconnect_delay_ms(), 2000)

    def test_demo_to_photo_has_no_old_colors(self):
        a = app_without_display()
        a.show_demo()
        image = np.full((960, 1100, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'new.png'
            self.assertTrue(cv2.imwrite(str(path), image))
            with patch.object(gui.filedialog, 'askopenfilename', return_value=str(path)):
                a.open_image()
        self.assertFalse(a.reader.locked)
        self.assertTrue(np.all(np.asarray(a.reader.terrain) == gui.UNKNOWN))

    def test_manual_quad_reads_white_map_without_markers(self):
        a = app_without_display()
        a.board.set_manual_polygon([[50,50], [550,50], [550,550], [50,550]])
        a._process_frame(np.full((600,600,3), 255, np.uint8))
        self.assertEqual(a.board.status, 'manual')
        self.assertTrue(np.all(np.asarray(a.reader.terrain) == gui.WHITE_PATH))
        for source, expected in [([50,50], [0,0]), ([550,550], [599,599])]:
            np.testing.assert_allclose(perspective_point(a.board.last_H, np.asarray(source)), expected, atol=1e-3)

    def test_resolution_change_invalidates_manual_geometry_and_map(self):
        a = app_without_display()
        a.board.set_manual_polygon([[50,50], [550,50], [550,550], [50,550]])
        a._process_frame(np.full((600,600,3), 255, np.uint8))
        a.reader.locked = True
        a._process_frame(np.full((720,960,3), 255, np.uint8))
        self.assertIsNone(a.board.manual_polygon)
        self.assertFalse(a.reader.locked)
        self.assertTrue(np.all(np.asarray(a.reader.terrain) == gui.UNKNOWN))

    def test_marker_mode_disables_manual_calibration(self):
        a = app_without_display()
        a.board.set_manual_polygon([[0,0], [500,0], [500,500], [0,500]])
        a.reader.locked = True
        a.use_marker_mode()
        self.assertIsNone(a.board.manual_polygon)
        self.assertIsNone(a.board.last_H)
        self.assertFalse(a.reader.locked)

    def test_four_clicks_apply_calibration_and_unlock_map(self):
        a = app_without_display()
        a._last_frame = np.full((600,600,3), 255, np.uint8)
        a.overlay = a._last_frame.copy()
        a.reader.locked = True
        a._preview_transform = ((500,500),(600,600))
        a.begin_corner_selection()
        for x,y in [(50,50),(550,50),(550,550),(50,550)]:
            a.on_corner_click(SimpleNamespace(x=50+x*500/600,y=50+y*500/600))
        self.assertFalse(a._selecting_corners)
        self.assertFalse(a.reader.locked)
        self.assertEqual(a.board.status,'manual')
        self.assertTrue(np.all(np.asarray(a.reader.terrain)==gui.WHITE_PATH))

    def test_corner_selection_freezes_camera_reads(self):
        a = app_without_display()
        a._selecting_corners = True
        def unexpected_read(): raise AssertionError('camera frame changed during corner selection')
        a.cap = SimpleNamespace(read=unexpected_read)
        a._tick()
        self.assertTrue(a._selecting_corners)

    def test_invalid_quad_is_rejected(self):
        for points in [[[0,0],[500,500],[500,0],[0,500]],
                       [[0,0],[0,500],[500,500],[500,0]],
                       [[0,0],[2,0],[2,2],[0,2]],
                       [[0,0],[500,0],[500,500],[float('nan'),500]]]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                validate_quad(points)

    def test_letterbox_click_maps_to_correct_camera_pixel(self):
        # A 1000x800 frame displayed at 500x400 in a 600x600 widget.
        self.assertEqual(preview_to_frame(50,100,(600,600),(500,400),(1000,800)), (0,0))
        self.assertEqual(preview_to_frame(300,300,(600,600),(500,400),(1000,800)), (500,400))
        self.assertIsNone(preview_to_frame(20,20,(600,600),(500,400),(1000,800)))

    def test_ids_reordered_to_match_users_camera_layout(self):
        centers = {1:(100,100), 2:(600,110), 3:(620,600), 0:(90,610)}
        markers = {i:np.asarray([[x-8,y-8],[x+8,y-8],[x+8,y+8],[x-8,y+8]], np.float32)
                   for i,(x,y) in centers.items()}
        self.assertEqual(order_marker_ids(markers,[0,1,2,3]), [1,2,3,0])
        with self.assertRaises(ValueError): order_marker_ids({0:markers[0]},[0,1,2,3])

    def test_default_does_not_load_someone_elses_calibration(self):
        a = app_without_display()
        a._try_load_default_calibration()
        self.assertIsNone(a.calibration)
        self.assertFalse(a.config['auto_load_calibration'])

    def test_tcl_paths_resolved_from_base_python_not_venv(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for folder, filename in [('tcl8.6','init.tcl'), ('tk8.6','tk.tcl')]:
                p = root/'tcl'/folder;p.mkdir(parents=True);(p/filename).write_text('test')
            env = {'TCL_LIBRARY':'wrong-old-path'}
            configure_tk_paths(root, 'win32', env)
            self.assertEqual(env['TCL_LIBRARY'], str(root/'tcl'/'tcl8.6'))
            self.assertEqual(env['TK_LIBRARY'], str(root/'tcl'/'tk8.6'))
        self.assertEqual(configure_tk_paths('/missing', 'linux', {}), {})


if __name__ == '__main__':
    unittest.main()
