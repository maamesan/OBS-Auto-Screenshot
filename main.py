from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from cv2_enumerate_cameras import enumerate_cameras


DEFAULT_FOLDER = Path(__file__).resolve().parent / "screenshots"
FULL_HD = (1920, 1080)


def comparison_image(frame):
    return cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)


def changed_percent(reference, current):
    difference = cv2.absdiff(reference, current)
    blue, green, red = cv2.split(difference)
    strongest = cv2.max(cv2.max(blue, green), red)
    _, changed = cv2.threshold(strongest, 24, 255, cv2.THRESH_BINARY)
    return 100 * cv2.countNonZero(changed) / changed.size


def save_frame(frame, folder):
    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise RuntimeError("映像をPNGに変換できませんでした。")
    filename = datetime.now().strftime("OBS_%Y%m%d_%H%M%S_%f.png")
    path = folder / filename
    with path.open("xb") as output:
        output.write(encoded.tobytes())
    return path


def monitor(folder, sensitivity, interval, stop, messages):
    camera = None
    try:
        device = next(
            (camera_info for camera_info in enumerate_cameras(cv2.CAP_DSHOW)
             if camera_info.name.strip().casefold() == "obs virtual camera"),
            None,
        )
        if device is None:
            raise RuntimeError("OBS Virtual Cameraが見つかりません。OBSのインストールと仮想カメラの開始を確認してください。")

        camera = cv2.VideoCapture(device.index, device.backend)
        if not camera.isOpened():
            raise RuntimeError("OBS Virtual Cameraを開けません。OBSで仮想カメラを開始してください。")

        width, height = FULL_HD
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if not camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height):
            camera.release()
            camera = cv2.VideoCapture(device.index, device.backend)
            if not camera.isOpened():
                raise RuntimeError("仮想カメラに再接続できません。OBSで仮想カメラを再開してください。")

        folder.mkdir(parents=True, exist_ok=True)
        reference = None
        next_save = 0.0
        last_frame = monotonic()

        while not stop.is_set():
            received, frame = camera.read()
            if stop.is_set():
                break
            now = monotonic()
            if not received or frame is None or frame.size == 0:
                if now - last_frame >= 5:
                    raise RuntimeError("仮想カメラから映像を取得できません。OBSの映像と仮想カメラの状態を確認してください。")
                stop.wait(0.1)
                continue

            last_frame = now
            current = comparison_image(frame)
            if reference is None:
                height, width = frame.shape[:2]
                status = f"監視中。入力解像度 {width}×{height}"
                if (width, height) != FULL_HD:
                    status += "。フルHDで撮るにはOBSの出力解像度を1920×1080に設定してください。"
                messages.put(("status", status))

            if reference is None or (
                now >= next_save and changed_percent(reference, current) >= sensitivity
            ):
                saved = save_frame(frame, folder)
                reference = current
                next_save = monotonic() + interval
                messages.put(("saved", saved.name))
    except Exception as error:
        if not stop.is_set():
            messages.put(("error", str(error)))
    finally:
        try:
            if camera is not None:
                camera.release()
        finally:
            messages.put(("finished", None))


class App:
    def __init__(self, root):
        self.root = root
        self.stop = Event()
        self.messages = SimpleQueue()
        self.folder = tk.StringVar(value=str(DEFAULT_FOLDER))
        self.sensitivity = tk.StringVar(value="2")
        self.interval = tk.StringVar(value="2")
        self.status = tk.StringVar(value="OBSで仮想カメラを開始してから、監視を開始してください。")
        self.last_saved = tk.StringVar()
        root.title("OBS 自動スクショ")
        root.minsize(550, 250)

        panel = ttk.Frame(root, padding=16)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="保存先").grid(row=0, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.folder).grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Button(panel, text="選択", command=self.choose_folder).grid(row=0, column=2)
        ttk.Button(panel, text="開く", command=self.open_folder).grid(row=0, column=3, padx=(8, 0))

        for row, label, variable in (
            (1, "変化した面積（%）", self.sensitivity),
            (2, "最短保存間隔（秒）", self.interval),
        ):
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=(8, 0))
            ttk.Entry(panel, textvariable=variable, width=10).grid(row=row, column=1, sticky="w", padx=8, pady=(8, 0))

        controls = ttk.Frame(panel)
        controls.grid(row=3, column=0, columnspan=4, sticky="w", pady=16)
        self.start_button = ttk.Button(controls, text="監視開始", command=self.start_monitoring)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="停止", command=self.stop_monitoring, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Label(panel, textvariable=self.status, wraplength=500).grid(row=4, columnspan=4, sticky="w")
        ttk.Label(panel, textvariable=self.last_saved, wraplength=500).grid(row=5, columnspan=4, sticky="w", pady=(8, 0))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll_messages)

    def choose_folder(self):
        folder = filedialog.askdirectory(parent=self.root)
        if folder:
            self.folder.set(folder)

    def output_folder(self):
        value = self.folder.get().strip()
        if not value:
            raise ValueError("保存先を指定してください。")
        return Path(value).expanduser().resolve()

    def open_folder(self):
        try:
            folder = self.output_folder()
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(folder)
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("保存先", str(error), parent=self.root)

    def start_monitoring(self):
        try:
            folder = self.output_folder()
            sensitivity = float(self.sensitivity.get())
            interval = float(self.interval.get())
            if not 0 < sensitivity <= 100 or not math.isfinite(interval) or interval < 0:
                raise ValueError
        except (ValueError, OSError, RuntimeError):
            messagebox.showerror(
                "設定を確認してください",
                "保存先、0より大きく100以下の変化面積、0以上の保存間隔を指定してください。",
                parent=self.root,
            )
            return

        self.stop.clear()
        self.status.set("OBS Virtual Cameraに接続中…")
        self.last_saved.set("")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        Thread(target=monitor, args=(folder, sensitivity, interval, self.stop, self.messages), daemon=True).start()

    def stop_monitoring(self):
        self.stop.set()
        self.stop_button.configure(state="disabled")
        self.status.set("停止中…")

    def close(self):
        self.stop.set()
        self.root.destroy()

    def poll_messages(self):
        while True:
            try:
                kind, value = self.messages.get_nowait()
            except Empty:
                break

            if kind == "finished":
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                if self.stop.is_set():
                    self.status.set("監視を停止しました。")
            elif kind == "saved":
                self.last_saved.set(f"最後の保存画像  {value}")
            elif kind == "error" or not self.stop.is_set():
                self.status.set(value)

        self.root.after(100, self.poll_messages)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
