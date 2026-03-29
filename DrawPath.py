# DrawPath.py
import numpy as np
from matplotlib.lines import Line2D

class DrawPath:
    def __init__(self, ax, canvas, step=0.1, show_instructions=True,
                 on_finish=None, on_short_click=None):
        self.ax = ax
        self.canvas = canvas
        self.step = float(step)
        self.show_instructions = show_instructions
        self.on_finish = on_finish
        self.on_short_click = on_short_click
        
        self.enabled = False
        self.is_drawing = False
        self.last_pt = None
        self.stroke_pts = []    # list[(x,y)] for actual stroke
        self.path_pts = []      # all the points
        self.current_line = None
        self.all_lines = []
        
        self.info_text = None
        self.press_xy = None
        self.move_thresh = 0.25
        self._cids = {} # event ids

    # Public API
    def enable(self):
        if self.enabled:
            return
        self.enabled = True
        self._connect_events()
        if self.show_instructions:
            self._show_info()
        self.canvas.draw_idle()

    def disable(self):
        if not self.enabled:
            return
        self.enabled = False
        self._disconnect_events()
        self._hide_info()
        self.canvas.draw_idle()

    def clear(self):
        self.stroke_pts.clear()
        self.path_pts.clear()
        if self.current_line is not None:
            self.current_line.remove()
        self.current_line = None
        
        for ln in self.all_lines:
            ln.remove()
        self.all_lines.clear()
        self.canvas.draw_idle()

    def get_path(self):
        if len(self.path_pts) == 0:
            return np.zeros((0, 2), dtype=float)
        return np.asarray(self.path_pts, dtype=float)

    # Events
    def _connect_events(self):
        fig = self.ax.figure
        self._cids['press'] = fig.canvas.mpl_connect('button_press_event', self._on_press)
        self._cids['move'] = fig.canvas.mpl_connect('motion_notify_event', self._on_move)
        self._cids['release'] = fig.canvas.mpl_connect('button_release_event', self._on_release)
        self._cids['key'] = fig.canvas.mpl_connect('key_press_event', self._on_key)

    def _disconnect_events(self):
        fig = self.ax.figure
        for k, cid in list(self._cids.items()):
            fig.canvas.mpl_disconnect(cid)
        self._cids.pop(k, None)

    def _in_axes(self, event):
        return (event.inaxes is self.ax)

    def _on_press(self, event):
        if not self.enabled or not self._in_axes(event) or event.button != 1:
            return
        
        self.is_drawing = True
        self.press_xy = (event.xdata, event.ydata) # save the press location
        self.stroke_pts = []
        self.last_pt = None
        
        self.current_line = Line2D([], [], color='black', lw=2,
                                   linestyle='-', solid_capstyle='round')
        self.ax.add_line(self.current_line)
        
        self._add_point_resampled(np.array([event.xdata, event.ydata]))
        self._update_current_line()
        self.canvas.draw_idle()

    def _on_move(self, event):
        if not (self.enabled and self.is_drawing and self._in_axes(event)):
            return
        self._add_point_resampled(np.array([event.xdata, event.ydata]))
        self._update_current_line()
        self.canvas.draw_idle()

    def _on_release(self, event):
        if not self.enabled:
            return
        
        moved = 0.0
        if self.press_xy is not None and event.inaxes is self.ax:
            dx = (event.xdata or 0) - self.press_xy[0]
            dy = (event.ydata or 0) - self.press_xy[1]
            moved = float(np.hypot(dx, dy))
        
        self.press_xy = None
        
        if not self.is_drawing:
            return

        # Short click -> only show a star, NO stroke
        if moved < self.move_thresh:
            self.is_drawing = False
            # delete the previous line
            if self.current_line is not None:
                self.current_line.remove()
                self.current_line = None
            self.stroke_pts = []
            self.last_pt = None
            self.canvas.draw_idle()
            
            if callable(self.on_short_click):
                try:
                    self.on_short_click(event.xdata, event.ydata)
                except Exception:
                    pass
            return

        # Complete the stroke and add to the path
        self.is_drawing = False
        if self.current_line is not None:
            self.all_lines.append(self.current_line)
            self.current_line = None
        
        self.path_pts.extend(self.stroke_pts)
        self.stroke_pts = []
        self.last_pt = None
        self.canvas.draw_idle()
        
        if callable(self.on_finish):
            try:
                self.on_finish()
            except Exception:
                pass

    def _on_key(self, event):
        if not self.enabled:
            return
        if event.key in ('c', 'C'):
            self.clear()
        elif event.key in ('e', 'E'):
            arr = self.get_path()
            np.savetxt("drawn_path.csv", arr, delimiter=",", header="x,y",
                       comments="", fmt="%.6f")
            print("[Saved] drawn_path.csv")
        elif event.key in ('escape',):
            self.disable()

    # Rendering helpers
    def _update_current_line(self):
        if self.current_line is not None and len(self.stroke_pts) > 0:
            xs, ys = zip(*self.stroke_pts)
            self.current_line.set_data(xs, ys)

    def _add_point_resampled(self, p):
        if self.last_pt is None:
            self.stroke_pts.append((float(p[0]), float(p[1])))
            self.last_pt = p
            return
        
        v = p - self.last_pt
        seg_len = np.hypot(v[0], v[1])
        if seg_len < 1e-9:
            return
            
        n_insert = int(np.floor(seg_len / self.step))
        if n_insert <= 0:
            return
            
        direction = v / seg_len
        for i in range(1, n_insert + 1):
            q = self.last_pt + direction * (i * self.step)
            self.stroke_pts.append((float(q[0]), float(q[1])))
            
        self.last_pt = self.last_pt + direction * (n_insert * self.step)

    def _show_info(self):
        txt = (
            "Drawing\n"
            f"step = {self.step}  [C]=Clear [E]=Export CSV [Esc]=Stop"
        )
        self._hide_info()
        self.info_text = self.ax.text(
            0.02, 0.98, txt, transform=self.ax.transAxes, va="top", ha="left",
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white",
                                  alpha=0.85, lw=0.5)
        )

    def _hide_info(self):
        if self.info_text is not None:
            self.info_text.remove()
        self.info_text = None