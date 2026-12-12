"""Live monitor: USB camera feed + red-target detection + XYZ distance estimate.

Monocular ranging (pinhole model)
---------------------------------
  Calibration: place the ball at a known distance Z0 (cm); measure its pixel
  width w0 in the frame.
      f_px = w0 * Z0 / D_cm        (D_cm = true ball diameter)
  Runtime:
      Z = f_px * D_cm / w          (w = current pixel width)
      X = (u - cx) * Z / f_px      (u = ball center x, cx = image center)
      Y = (v - cy) * Z / f_px      (v = ball center y, cy = image center)
      range = sqrt(X^2 + Y^2 + Z^2)

  Camera frame: origin at the lens, +Z along the optical axis (away from
  camera), +X right, +Y down (positive Y = target below the optical axis).

Deps: tkinter (stdlib) + PIL + numpy + ffmpeg (DirectShow). No OpenCV needed.
Run:  python live_view.py
Keys: SPACE = snapshot, Q / ESC = quit
"""
import json
import os
import subprocess
import threading
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

# ---------------- config ----------------
CAM = 'video=USB Camera'
CAM_W, CAM_H = 1280, 720
VIEW_W, VIEW_H = 760, 428
DOWNSCALE = 8
CALIB_PATH = r'D:\date\camera_check\calib.json'
SNAPSHOT_DIR = r'D:\date\camera_check\snapshots'
LOG_PATH = r'D:\date\camera_check\xyz_log.csv'
FONT_PATH = r'C:\Windows\Fonts\consola.ttf'

R_MIN, RG_MIN, RB_MIN = 90, 45, 45


def red_mask(a):
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return (R > R_MIN) & (R - G > RG_MIN) & (R - B > RB_MIN)


def fmt(v, nd=1):
    return '--' if v is None else f'{v:.{nd}f}'


class FrameSource(threading.Thread):
    """ffmpeg DirectShow -> rawvideo pipe -> numpy frames."""

    def __init__(self):
        super().__init__(daemon=True)
        self.frame_bytes = CAM_W * CAM_H * 3
        self.latest = None
        self.lock = threading.Lock()
        self.stop_flag = False
        self.err = None
        self.count = 0
        self.proc = None

    def run(self):
        cmd = [
            'ffmpeg', '-hide_banner', '-loglevel', 'error',
            '-f', 'dshow', '-rtbufsize', '32M',
            '-video_size', f'{CAM_W}x{CAM_H}', '-framerate', '30',
            '-vcodec', 'mjpeg', '-i', CAM,
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE,
                                         bufsize=self.frame_bytes * 2)
        except Exception as e:  # noqa: BLE001
            self.err = f'ffmpeg failed to start: {e}'
            return
        while not self.stop_flag:
            buf = self.proc.stdout.read(self.frame_bytes)
            if not buf or len(buf) < self.frame_bytes:
                self.err = 'video stream lost (camera busy or unplugged)'
                break
            arr = np.frombuffer(buf, np.uint8).reshape(CAM_H, CAM_W, 3)
            with self.lock:
                self.latest = arr
                self.count += 1
        self.terminate()

    def terminate(self):
        self.stop_flag = True
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def get(self):
        with self.lock:
            return None if self.latest is None else self.latest.copy()


class App:
    def __init__(self, root):
        self.root = root
        root.title('Fruit localization - live view (USB Camera + XYZ)')
        root.configure(bg='#111')
        root.geometry(f'{VIEW_W + 330}x{VIEW_H + 130}+40+30')

        self.src = FrameSource()
        self.src.start()

        self.calib = self.load_calib()
        self.prev_seed = None
        self.ema = {'Z': None, 'X': None, 'Y': None}
        self.last_detect = 0.0
        self.cur = {}
        self.log_rows = []

        try:
            self.font = ImageFont.truetype(FONT_PATH, 20)
            self.font_s = ImageFont.truetype(FONT_PATH, 15)
        except Exception:  # noqa: BLE001
            self.font = self.font_s = ImageFont.load_default()
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)

        self.build_ui()
        self.tick()

    # ---------- calibration persistence ----------
    def load_calib(self):
        d = {'D_cm': 9.0, 'Z0_cm': 30.0, 'f_px': None, 'w0': None, 'source': None}
        if os.path.exists(CALIB_PATH):
            try:
                with open(CALIB_PATH, 'r', encoding='utf-8') as f:
                    d.update(json.load(f))
            except Exception:  # noqa: BLE001
                pass
        return d

    def save_calib(self):
        with open(CALIB_PATH, 'w', encoding='utf-8') as f:
            json.dump(self.calib, f, ensure_ascii=False, indent=2)

    # ---------- UI ----------
    def build_ui(self):
        main = tk.Frame(self.root, bg='#111')
        main.pack(fill='both', expand=True)

        left = tk.Frame(main, bg='#111')
        left.pack(side='left', fill='both', expand=True)

        self.video = tk.Label(left, bg='#000', width=VIEW_W, height=VIEW_H)
        self.video.pack(padx=6, pady=6)

        self.status = tk.Label(left, text='starting camera...', fg='#7CFC00', bg='#111',
                               font=('Consolas', 10), anchor='w', justify='left')
        self.status.pack(fill='x', padx=8, pady=(0, 6))

        right = tk.Frame(main, bg='#181818', width=300)
        right.pack(side='right', fill='y')
        right.pack_propagate(False)

        tk.Label(right, text='MEASUREMENT', fg='#fff', bg='#181818',
                 font=('Consolas', 12, 'bold')).pack(anchor='w', padx=12, pady=(12, 4))

        self.vars = {}
        for key, label in [('w', 'ball width w (px)'), ('Z', 'Z depth (cm)'),
                           ('X', 'X lateral (cm)'), ('Y', 'Y vertical (cm)'),
                           ('range', 'range (cm)'), ('f', 'focal f_px'),
                           ('cands', 'red candidates')]:
            row = tk.Frame(right, bg='#181818')
            row.pack(fill='x', padx=12, pady=2)
            tk.Label(row, text=label, fg='#aaa', bg='#181818', width=16, anchor='w',
                     font=('Consolas', 10)).pack(side='left')
            v = tk.StringVar(value='--')
            tk.Label(row, textvariable=v, fg='#7CFC00', bg='#181818',
                     font=('Consolas', 13, 'bold'), anchor='e').pack(side='right')
            self.vars[key] = v

        tk.Frame(right, bg='#333', height=1).pack(fill='x', padx=12, pady=8)

        tk.Label(right, text='CALIBRATION', fg='#fff', bg='#181818',
                 font=('Consolas', 12, 'bold')).pack(anchor='w', padx=12)
        cf = tk.Frame(right, bg='#181818')
        cf.pack(fill='x', padx=12, pady=4)
        tk.Label(cf, text='ball diameter D (cm)', fg='#aaa', bg='#181818',
                 font=('Consolas', 10)).grid(row=0, column=0, sticky='w')
        self.e_d = tk.Entry(cf, width=7, bg='#222', fg='#eee', insertbackground='#eee')
        self.e_d.insert(0, str(self.calib['D_cm']))
        self.e_d.grid(row=0, column=1, padx=6, pady=2)
        tk.Label(cf, text='known distance Z0 (cm)', fg='#aaa', bg='#181818',
                 font=('Consolas', 10)).grid(row=1, column=0, sticky='w')
        self.e_z = tk.Entry(cf, width=7, bg='#222', fg='#eee', insertbackground='#eee')
        self.e_z.insert(0, str(self.calib['Z0_cm']))
        self.e_z.grid(row=1, column=1, padx=6, pady=2)

        tk.Label(cf, text='f_px (manual)', fg='#aaa', bg='#181818',
                 font=('Consolas', 10)).grid(row=2, column=0, sticky='w')
        self.e_f = tk.Entry(cf, width=7, bg='#222', fg='#eee', insertbackground='#eee')
        self.e_f.insert(0, '' if self.calib.get('f_px') is None else f"{self.calib['f_px']:.0f}")
        self.e_f.grid(row=2, column=1, padx=6, pady=2)
        tk.Button(cf, text='apply f_px', command=self.apply_fpx,
                  bg='#2d6cdf', fg='#fff', font=('Consolas', 9)).grid(row=2, column=2, padx=4)
        tk.Button(cf, text='est. 3.6mm lens', command=self.estimate_fpx,
                  bg='#4a4a4a', fg='#fff', font=('Consolas', 9)).grid(row=3, column=2, padx=4)
        tk.Label(cf, text='(1/2.7 \u2192 1/3 \u2192 1/4 sensor)', fg='#666', bg='#181818',
                 font=('Consolas', 8)).grid(row=3, column=0, columnspan=2, sticky='w')

        bf = tk.Frame(right, bg='#181818')
        bf.pack(fill='x', padx=12, pady=6)
        tk.Button(bf, text='Calibrate on current frame', command=self.do_calibrate,
                  bg='#2d6cdf', fg='#fff', font=('Consolas', 10)).pack(side='left')
        tk.Button(bf, text='Snapshot', command=self.snapshot,
                  bg='#444', fg='#fff', font=('Consolas', 10)).pack(side='left', padx=6)

        self.calib_lbl = tk.Label(
            right,
            text='Not calibrated. Enter D and Z0, hold ball at Z0, then Calibrate.',
            fg='#ffb347', bg='#181818', wraplength=260, justify='left',
            font=('Consolas', 9))
        self.calib_lbl.pack(anchor='w', padx=12, pady=(0, 6))
        self.refresh_calib_label()

        tk.Frame(right, bg='#333', height=1).pack(fill='x', padx=12, pady=6)
        tk.Label(right, text='EVENTS', fg='#fff', bg='#181818',
                 font=('Consolas', 12, 'bold')).pack(anchor='w', padx=12)
        self.log = tk.Text(right, height=7, bg='#0d0d0d', fg='#8ff', font=('Consolas', 9),
                           insertbackground='#8ff', relief='flat')
        self.log.pack(fill='both', expand=True, padx=12, pady=6)
        self.log_line('ready. SPACE=snapshot  Q=quit')

    # ---------- actions ----------
    def refresh_calib_label(self):
        f_px = self.calib.get('f_px')
        src = self.calib.get('source') or 'unknown'
        if not f_px:
            self.calib_lbl.config(
                text='Not calibrated. Measure a known distance Z0 and hit Calibrate.',
                fg='#ffb347')
            return
        if str(src).startswith('est'):
            self.calib_lbl.config(
                text=f'ESTIMATED (not measured) f_px={f_px:.0f}  [{src}]  '
                     f'Z error scales with sensor-size error',
                fg='#ffb347')
        else:
            self.calib_lbl.config(text=f'f_px={f_px:.0f}  [{src}]', fg='#7CFC00')

    def do_calibrate(self):
        det = self.cur.get('det')
        if not det:
            self.calib_lbl.config(text='No target detected in current frame.')
            return
        if any(det.get('clip', {}).values()):
            self.calib_lbl.config(text='Target is out of frame - cannot calibrate.')
            return
        try:
            D = float(self.e_d.get())
            Z0 = float(self.e_z.get())
        except ValueError:
            self.calib_lbl.config(text='D and Z0 must be numbers.')
            return
        f_px = det['w'] * Z0 / D
        self.calib.update({'D_cm': D, 'Z0_cm': Z0, 'f_px': f_px, 'w0': det['w'],
                           'source': f'measured Z0={Z0}cm'})
        self.save_calib()
        self.calib_lbl.config(
            text=f'Calibrated: f_px={f_px:.0f}  D={D}cm  Z0={Z0}cm  w0={det["w"]}px')
        self.log_line(f'calibrated f_px={f_px:.0f} w0={det["w"]}px')

    def apply_fpx(self):
        try:
            f_px = float(self.e_f.get())
        except ValueError:
            self.calib_lbl.config(text='f_px must be a number.')
            return
        self.calib.update({'f_px': f_px, 'source': 'manual'})
        self.save_calib()
        self.ema = {'Z': None, 'X': None, 'Y': None}
        self.refresh_calib_label()
        self.log_line(f'f_px manual = {f_px:.0f}')

    def estimate_fpx(self):
        """按 f=3.6mm 与常见靶面估算像素焦距（未实测，仅作量级参考）。"""
        D = float(self.e_d.get() or 9.0)
        f_mm = 3.6
        # 靶面宽度 (mm) -> f_px = f_mm / (sensor_w_mm / CAM_W)
        presets = {'1/2.7in': 5.27, '1/3in': 4.80, '1/4in': 3.60}
        vals = {k: f_mm / (w / CAM_W) for k, w in presets.items()}
        mid = vals['1/3in']
        self.calib.update({'D_cm': D, 'f_px': mid, 'source': 'est f=3.6mm 1/3in'})
        self.save_calib()
        self.e_d.delete(0, 'end'); self.e_d.insert(0, str(D))
        self.e_f.delete(0, 'end'); self.e_f.insert(0, f'{mid:.0f}')
        self.ema = {'Z': None, 'X': None, 'Y': None}
        text = '  '.join(f'{k}={v:.0f}' for k, v in vals.items())
        self.refresh_calib_label()
        self.log_line(f'estimate f_px {text}')

    def snapshot(self):
        frame = self.src.get()
        if frame is None:
            return
        img = self.render(frame)
        p = os.path.join(SNAPSHOT_DIR, time.strftime('snap_%H%M%S.jpg'))
        img.save(p, quality=92)
        self.log_line(f'snapshot {os.path.basename(p)}')

    def log_line(self, s):
        self.log.insert('end', time.strftime('%H:%M:%S ') + s + '\n')
        self.log.see('end')

    # ---------- detection ----------
    def detect(self, frame):
        small = frame[::DOWNSCALE, ::DOWNSCALE]
        mask = red_mask(small.astype(np.int16))
        if mask.sum() < 30:
            self.prev_seed = None
            return None

        # 膨胀一次（1 cell = 8px），把阴影/色带切碎的球体合并成一块
        mask = (mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0)
                | np.roll(mask, 1, 1) | np.roll(mask, -1, 1))

        h, w = mask.shape
        seen = np.zeros((h, w), bool)
        cands = []
        ys_all, xs_all = np.nonzero(mask)
        for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
            if seen[sy, sx]:
                continue
            stack = [(sy, sx)]
            seen[sy, sx] = True
            cys, cxs = [], []
            while stack:
                cy, cx = stack.pop()
                cys.append(cy)
                cxs.append(cx)
                for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            bw_cells = max(cxs) - min(cxs) + 1
            bh_cells = max(cys) - min(cys) + 1
            area_px = len(cys) * DOWNSCALE * DOWNSCALE
            if area_px < 800:
                continue
            fill = len(cys) / (bw_cells * bh_cells)
            aspect = bw_cells / bh_cells
            if fill < 0.45 or not (0.30 <= aspect <= 3.2):
                continue
            x0, x1 = min(cxs) * DOWNSCALE, (max(cxs) + 1) * DOWNSCALE
            y0, y1 = min(cys) * DOWNSCALE, (max(cys) + 1) * DOWNSCALE
            cands.append(dict(area=area_px, fill=fill, bbox=(x0, y0, x1, y1),
                              center=((x0 + x1) // 2, (y0 + y1) // 2),
                              w=max(x1 - x0, 1), h=max(y1 - y0, 1)))

        if not cands:
            self.prev_seed = None
            return None

        # 面积优先：目标球通常是画面里最大的红色块。
        # 只有当最大两块面积接近（<1.35 倍）时，才用连续性/最近距离来决定，
        # 避免“把远处小红块当成球”或“球一大就换目标”。
        cands.sort(key=lambda c: -c['area'])
        best = cands[0]
        if len(cands) > 1 and self.prev_seed is not None:
            a0, a1 = cands[0]['area'], cands[1]['area']
            if a1 >= a0 / 1.35:
                px, py = self.prev_seed
                near = min(cands[:3], key=lambda c: (c['center'][0] - px) ** 2
                           + (c['center'][1] - py) ** 2)
                best = near

        self.prev_seed = best['center']

        x0, y0, x1, y1 = best['bbox']
        g = frame[y0:y1, x0:x1].astype(np.int16)
        if g.size and g.shape[0] > 2 and g.shape[1] > 2:
            gray = g.mean(axis=2)
            sharp = float((np.abs(np.diff(gray, axis=1)).mean() +
                           np.abs(np.diff(gray, axis=0)).mean()) / 2)
        else:
            sharp = 0.0

        best['sharp'] = sharp
        best['clip'] = dict(left=best['bbox'][0] <= 2, top=best['bbox'][1] <= 2,
                            right=best['bbox'][2] >= CAM_W - 3,
                            bottom=best['bbox'][3] >= CAM_H - 3)
        best['n_cand'] = len(cands)
        return best

    def solve_xyz(self, det):
        f_px = self.calib.get('f_px')
        D = self.calib.get('D_cm')
        if not f_px or not det:
            return {}
        Z = f_px * D / det['w']
        cx, cy = CAM_W / 2, CAM_H / 2
        X = (det['center'][0] - cx) * Z / f_px
        Y = (det['center'][1] - cy) * Z / f_px
        rng = float(np.sqrt(X * X + Y * Y + Z * Z))
        clipped = any(det.get('clip', {}).values())
        return dict(Z=Z, X=X, Y=Y, range=rng, reliable=not clipped)

    # ---------- rendering ----------
    def render(self, frame):
        det = self.cur.get('det')
        xyz = self.cur.get('xyz', {})
        img = Image.fromarray(frame)
        dr = ImageDraw.Draw(img)

        cx, cy = CAM_W // 2, CAM_H // 2
        dr.line([(cx - 30, cy), (cx + 30, cy)], fill=(0, 255, 0), width=2)
        dr.line([(cx, cy - 30), (cx, cy + 30)], fill=(0, 255, 0), width=2)

        if det:
            x0, y0, x1, y1 = det['bbox']
            dr.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
            bx, by = det['center']
            dr.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(255, 255, 0))
            dr.line([(cx, cy), (bx, by)], fill=(255, 255, 0), width=1)
            txt = (f"w={det['w']}px  Z={fmt(xyz.get('Z'))}cm  "
                   f"X={fmt(xyz.get('X'))}cm  Y={fmt(xyz.get('Y'))}cm")
            dr.rectangle([8, 8, 8 + 9 * len(txt), 38], fill=(0, 0, 0))
            dr.text((14, 14), txt, fill=(0, 255, 120), font=self.font_s)
            if xyz:
                dr.text((14, 42), f"range {fmt(xyz['range'])} cm", fill=(255, 200, 0), font=self.font)
            clipped = [k for k, v in det.get('clip', {}).items() if v]
            if clipped:
                msg = 'OUT OF FRAME: ' + ', '.join(c.upper() for c in clipped) + ' - range unreliable'
                dr.rectangle([8, 74, 8 + 9 * len(msg), 104], fill=(80, 0, 0))
                dr.text((14, 80), msg, fill=(255, 180, 180), font=self.font_s)
        else:
            dr.text((14, 14), 'NO RED TARGET', fill=(255, 80, 80), font=self.font)

        state = 'calibrated' if self.calib.get('f_px') else 'not calibrated'
        dr.text((14, CAM_H - 30),
                f'f_px={fmt(self.calib.get("f_px"), 0)}  {state}  '
                f'{time.strftime("%H:%M:%S")}',
                fill=(200, 200, 255), font=self.font_s)
        return img

    # ---------- main loop ----------
    def tick(self):
        frame = self.src.get()
        if self.src.err:
            self.status.config(text=f'camera error: {self.src.err}', fg='#ff6060')
        if frame is not None:
            now = time.time()
            if now - self.last_detect > 0.1:
                det = self.detect(frame)
                self.last_detect = now
                xyz = {}
                if det:
                    xyz = self.solve_xyz(det)
                    for k in ('Z', 'X', 'Y'):
                        if k in xyz:
                            self.ema[k] = xyz[k] if self.ema[k] is None else 0.7 * self.ema[k] + 0.3 * xyz[k]
                            xyz[k] = self.ema[k]
                self.cur = {'det': det, 'xyz': xyz}

            img = self.render(frame)
            photo = ImageTk.PhotoImage(img.resize((VIEW_W, VIEW_H), Image.BILINEAR))
            self.video.configure(image=photo)
            self.video.image = photo

            det = self.cur.get('det')
            xyz = self.cur.get('xyz', {})
            self.vars['w'].set(f"{det['w']}" if det else '--')
            for k in ('Z', 'X', 'Y', 'range'):
                self.vars[k].set(fmt(xyz.get(k)) if xyz else '--')
            self.vars['f'].set(fmt(self.calib.get('f_px'), 0))
            self.vars['cands'].set(f"{det['n_cand']}" if det else '--')
            self.status.config(
                text=f"camera {CAM_W}x{CAM_H}  frames={self.src.count}  "
                     f"{'target locked' if det else 'no target'}  "
                     f"sharpness {fmt(det['sharp']) if det else '--'}"
                     f"{'' if not det or xyz.get('reliable', True) else '  [clipped]'}",
                fg='#7CFC00' if det else '#ffb347')

            if det and xyz:
                self.log_rows.append((time.strftime('%H:%M:%S'), det['w'],
                                      round(xyz.get('Z', 0), 1), round(xyz.get('X', 0), 1),
                                      round(xyz.get('Y', 0), 1)))

        self.root.after(50, self.tick)

    def on_close(self):
        self.src.terminate()
        try:
            if self.log_rows:
                with open(LOG_PATH, 'w', encoding='utf-8') as f:
                    f.write('time,w_px,Z_cm,X_cm,Y_cm\n')
                    for r in self.log_rows:
                        f.write(','.join(str(x) for x in r) + '\n')
        except Exception:  # noqa: BLE001
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    app = App(root)
    root.bind('<space>', lambda e: app.snapshot())
    root.bind('<Escape>', lambda e: app.on_close())
    root.bind('<q>', lambda e: app.on_close())
    root.protocol('WM_DELETE_WINDOW', app.on_close)
    root.mainloop()


if __name__ == '__main__':
    main()
