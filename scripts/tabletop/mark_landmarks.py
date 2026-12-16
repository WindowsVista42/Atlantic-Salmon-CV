"""Click anatomical landmarks and save a CSV for train_mfld.py."""

import argparse
import csv
import math
import os
from pathlib import Path
import tempfile
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def csv_fields(landmarks):
    return ["image", "fish_id", *(f"{name}_{axis}" for name in landmarks for axis in "xy")]


def load_csv(path, fields):
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = set(fields) - {"fish_id"}
        columns = set(reader.fieldnames or [])
        if not required <= columns or not columns <= set(fields):
            raise ValueError("Existing CSV columns do not match --landmarks. Use the same names or a different --csv.")
        rows = {}
        for row in reader:
            filename = row["image"]
            if not filename or filename in rows or None in row or None in row.values():
                raise ValueError("Existing CSV has a missing or duplicate image path, or a malformed row.")
            row["fish_id"] = row.get("fish_id", "").strip() or filename
            rows[filename] = row
    return rows


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows.values())
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def image_point(x, y, origin, display_size, source_size):
    left, top = origin
    width, height = display_size
    dx, dy = x - left, y - top
    if 0 <= dx < width and 0 <= dy < height:
        return math.floor(dx * source_size[0] / width), math.floor(dy * source_size[1] / height)
    return None


class Marker:
    def __init__(self, root, directory, files, csv_path, landmarks, rows):
        self.root = root
        self.directory, self.files = directory, files
        self.csv_path, self.landmarks, self.rows = csv_path, landmarks, rows
        self.fields = csv_fields(landmarks)
        self.index = next((i for i, name in enumerate(files) if name not in rows), 0)
        self.image = None
        self.active = None
        self.history = []
        self.zoom = 1.0
        self.fish_id = tk.StringVar()
        self.heading = tk.StringVar()
        self.status = tk.StringVar()

        root.title("Fish landmark marker")
        root.geometry("1100x720")
        root.minsize(720, 440)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        top = ttk.Frame(root, padding=(12, 9))
        top.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Button(top, text="← Previous", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(top, text="Next →", command=lambda: self.move(1)).pack(side="left", padx=(4, 12))
        ttk.Label(top, textvariable=self.heading).pack(side="left")
        ttk.Button(top, text="+", width=3, command=lambda: self.change_zoom(1.5)).pack(side="right")
        ttk.Button(top, text="−", width=3, command=lambda: self.change_zoom(1 / 1.5)).pack(side="right")
        ttk.Button(top, text="Fit", command=self.fit).pack(side="right", padx=4)

        viewer = ttk.Frame(root)
        viewer.grid(row=1, column=0, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewer, background="#1b222a", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        horizontal = ttk.Scrollbar(viewer, orient="horizontal", command=self.canvas.xview)
        vertical = ttk.Scrollbar(viewer, orient="vertical", command=self.canvas.yview)
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.canvas.bind("<Configure>", self.draw_image)
        self.canvas.bind("<Button-1>", self.mark)

        sidebar = ttk.Frame(root, padding=(12, 8))
        sidebar.grid(row=1, column=1, sticky="nsew")
        sidebar.rowconfigure(3, weight=1)
        ttk.Label(sidebar, text="Fish ID").grid(row=0, column=0, sticky="w")
        self.fish_entry = ttk.Entry(sidebar, textvariable=self.fish_id, width=24)
        self.fish_entry.grid(row=1, column=0, sticky="ew", pady=(3, 10))
        self.fish_entry.bind("<Return>", self.finish_fish_id)
        self.fish_entry.bind("<FocusOut>", self.finish_fish_id)
        ttk.Label(sidebar, text="Landmarks").grid(row=2, column=0, sticky="w")
        self.points_list = tk.Listbox(sidebar, width=25, height=8, exportselection=False)
        self.points_list.grid(row=3, column=0, sticky="nsew", pady=(3, 8))
        self.points_list.bind("<<ListboxSelect>>", self.select_landmark)
        scrollbar = ttk.Scrollbar(sidebar, orient="vertical", command=self.points_list.yview)
        scrollbar.grid(row=3, column=1, sticky="ns", pady=(3, 8))
        self.points_list.configure(yscrollcommand=scrollbar.set)
        ttk.Button(sidebar, text="Skip landmark (S)", command=self.skip).grid(row=4, column=0, sticky="ew")
        ttk.Button(sidebar, text="Undo (Backspace)", command=self.undo).grid(row=5, column=0, sticky="ew", pady=4)
        ttk.Label(root, textvariable=self.status, padding=(12, 7)).grid(
            row=2, column=0, columnspan=2, sticky="w"
        )

        root.bind("<Right>", lambda event: self.shortcut(event, lambda: self.move(1)))
        root.bind("<Left>", lambda event: self.shortcut(event, lambda: self.move(-1)))
        root.bind("<Return>", lambda event: self.shortcut(event, lambda: self.move(1)))
        root.bind("<Key-s>", lambda event: self.shortcut(event, self.skip))
        root.bind("<BackSpace>", lambda event: self.shortcut(event, self.undo))
        root.protocol("WM_DELETE_WINDOW", self.close)
        if not self.open_image(self.index):
            self.move(1)

    def shortcut(self, event, action):
        if event.widget is not self.fish_entry:
            action()
            return "break"
        return None

    def open_image(self, index):
        filename = self.files[index]
        row = self.rows.get(filename, {})
        try:
            with Image.open(self.directory / filename) as source:
                # Use the same raw orientation as train_mfld.py, including for JPEGs.
                image = source.convert("RGB")
            points = []
            for name in self.landmarks:
                x, y = (row.get(f"{name}_{axis}", "").strip() for axis in "xy")
                if not x and not y:
                    points.append(None)
                else:
                    point = (float(x), float(y))
                    if not all(0 <= value < limit for value, limit in zip(point, image.size)):
                        raise ValueError(f"Invalid coordinates for {name}")
                    points.append(tuple(int(value) if value.is_integer() else value for value in point))
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot open image and labels", f"{filename}\n{error}", parent=self.root)
            return False
        self.index, self.image, self.points = index, image, points
        self.fish_id.set(row.get("fish_id") or filename)
        self.history.clear()
        self.active = next((i for i, point in enumerate(points) if point is None), 0)
        self.heading.set(f"{index + 1} / {len(self.files)}   {filename}")
        self.fit()
        self.refresh()
        return True

    def move(self, step):
        if self.image is not None and not self.save():
            return
        for index in range(self.index + step, len(self.files) if step > 0 else -1, step):
            if self.open_image(index):
                return
        self.status.set("Last image. Labels saved." if step > 0 else "First image.")

    def finish_fish_id(self, event):
        if self.image is not None:
            self.save()
        if event.keysym == "Return":
            self.canvas.focus_set()
            return "break"
        return None

    def close(self):
        if self.image is None or self.save():
            self.root.destroy()

    def save(self):
        filename = self.files[self.index]
        row = {"image": filename, "fish_id": self.fish_id.get().strip() or filename}
        for name, point in zip(self.landmarks, self.points):
            x, y = point if point is not None else ("", "")
            row.update({f"{name}_x": str(x), f"{name}_y": str(y)})
        previous = self.rows.get(filename)
        has_landmarks = any(point is not None for point in self.points)
        if has_landmarks:
            if previous == row:
                return True
            self.rows[filename] = row
        elif previous is not None:
            del self.rows[filename]
        else:
            return True
        try:
            write_csv(self.csv_path, self.fields, self.rows)
        except OSError as error:
            if previous is None:
                self.rows.pop(filename, None)
            else:
                self.rows[filename] = previous
            messagebox.showerror("Labels could not be saved", str(error), parent=self.root)
            return False
        return True

    def refresh(self):
        self.points_list.delete(0, tk.END)
        for name, point in zip(self.landmarks, self.points):
            self.points_list.insert(tk.END, f"{'✓' if point is not None else '·'}  {name}")
        if self.active is None:
            self.status.set("Press Enter for the next image, or select a landmark to revise it.")
        else:
            self.points_list.selection_set(self.active)
            self.points_list.see(self.active)
            self.status.set(f"Click {self.landmarks[self.active]} on the image.")
        self.draw_points()

    def select_landmark(self, _event):
        selection = self.points_list.curselection()
        if selection:
            self.active = selection[0]
            self.status.set(f"Click {self.landmarks[self.active]} on the image.")

    def fit(self):
        self.zoom = 1.0
        self.draw_image()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def change_zoom(self, factor):
        self.zoom = min(6, max(1, self.zoom * factor))
        self.draw_image()

    def draw_image(self, _event=None):
        if self.image is None:
            return
        viewport_w, viewport_h = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(viewport_w / self.image.width, viewport_h / self.image.height) * self.zoom
        width, height = (max(1, round(length * scale)) for length in self.image.size)
        self.display_size = (width, height)
        self.origin = (max(0, (viewport_w - width) // 2), max(0, (viewport_h - height) // 2))
        resized = self.image.resize(self.display_size, Image.Resampling.LANCZOS)
        self.preview = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.configure(scrollregion=(0, 0, max(width, viewport_w), max(height, viewport_h)))
        self.canvas.create_image(*self.origin, image=self.preview, anchor="nw")
        self.draw_points()

    def draw_points(self):
        self.canvas.delete("point")
        if self.image is None:
            return
        left, top = self.origin
        width, height = self.display_size
        for name, point in zip(self.landmarks, self.points):
            if point is None:
                continue
            x, y = point
            x = left + (x + 0.5) * width / self.image.width
            y = top + (y + 0.5) * height / self.image.height
            self.canvas.create_oval(x - 4, y - 4, x + 4, y + 4,
                                    fill="#ffe16b", outline="#1b222a", width=2, tags="point")
            self.canvas.create_text(x + 8, y + 1, text=name, anchor="w", fill="#1b222a", tags="point")
            self.canvas.create_text(x + 7, y, text=name, anchor="w", fill="#ffe16b", tags="point")

    def mark(self, event):
        self.canvas.focus_set()
        if self.image is not None and self.active is not None:
            point = image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y),
                                self.origin, self.display_size, self.image.size)
            if point is not None:
                self.change_point(point)

    def skip(self):
        if self.active is not None:
            self.change_point(None)

    def change_point(self, point):
        index = self.active
        previous = self.points[index]
        self.points[index] = point
        if not self.save():
            self.points[index] = previous
            return
        self.history.append((index, previous))
        self.active = index + 1 if index + 1 < len(self.points) else None
        self.refresh()

    def undo(self):
        if not self.history:
            return
        index, previous = self.history[-1]
        current = self.points[index]
        self.points[index] = previous
        if not self.save():
            self.points[index] = current
            return
        self.history.pop()
        self.active = index
        self.refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Image file or image folder")
    parser.add_argument("--csv", type=Path, default=Path("labels.csv"))
    parser.add_argument("--landmarks", nargs="+", default=["snout", "tail_fork"],
                        help="Landmark names in click order (default: snout tail_fork)")
    args = parser.parse_args()
    if len(set(args.landmarks)) != len(args.landmarks) or any(not name.strip() for name in args.landmarks):
        parser.error("Landmark names must be nonempty and unique.")
    target = args.images.resolve()
    if target.is_file():
        directory, files = target.parent, [target.name]
    elif target.is_dir():
        directory = target
        files = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*")
                       if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    else:
        parser.error(f"Image path does not exist: {target}")
    if not files:
        parser.error(f"No supported images in {directory}")
    csv_path = args.csv.resolve()
    if csv_path.suffix.lower() != ".csv" or csv_path == target:
        parser.error("--csv must be a separate CSV file.")
    try:
        rows = load_csv(csv_path, csv_fields(args.landmarks))
        root = tk.Tk()
    except (OSError, ValueError, tk.TclError) as error:
        parser.error(str(error))
    Marker(root, directory, files, csv_path, args.landmarks, rows)
    root.mainloop()


if __name__ == "__main__":
    main()
