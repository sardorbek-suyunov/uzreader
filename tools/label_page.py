"""Label printed lines locally. Reused (disclosed): Tkinter, Pillow, NumPy."""
from __future__ import annotations

import hashlib
import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from uzreader.preprocess import preprocess_page, segment_lines


def atomic_write(path: Path, payload: bytes) -> None:
    """Keep the previous file intact until its replacement is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def png(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def single_field(value: str, name: str) -> str:
    if not value.strip() or "\t" in value or (value + "x").splitlines() != [value + "x"]:
        raise ValueError(f"{name} must be one line of text without tabs.")
    return value


class LabelPage:
    def __init__(self, folder: Path, page_id: str, script: str, labeler: str,
                 state: dict, flat: np.ndarray):
        self.folder, self.page_id, self.script, self.labeler = folder, page_id, script, labeler
        self.state, self.flat = state, flat
        self.boxes = state["boxes"]
        self.state_path = folder / ".labeling" / f"{page_id}.json"
        self.tsv = folder / "labels.tsv"
        self.labels = {}
        filenames = {self.filename(i): i for i in range(len(self.boxes))}
        for line in self.read_tsv():
            fields = line.split("\t")
            if fields[0] in filenames and len(fields) >= 3 and fields[2] == page_id:
                self.labels[filenames[fields[0]]] = fields[1]

    @classmethod
    def open(cls, photo: Path, page_id: str, script: str, labeler: str,
             raw: Path = Path("data/raw")) -> LabelPage:
        prefix = {"latin": "lat", "cyrillic": "cyr"}.get(script)
        if not prefix or not re.fullmatch(prefix + r"_[a-z0-9][a-z0-9_-]{0,79}", page_id):
            raise ValueError("The page ID must match the script (lat_ or cyr_) and use lowercase letters, digits, underscores or hyphens.")
        labeler = single_field(labeler.strip(), "Labeler")
        folder = raw / script
        cache = folder / ".labeling"
        state_path = cache / f"{page_id}.json"
        flat_path = cache / f"{page_id}.png"
        source = photo.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["photo_sha256"] != digest:
                raise ValueError("This page ID belongs to a different photo.")
            with Image.open(flat_path) as image:
                flat = np.asarray(image)
        else:
            tsv = folder / "labels.tsv"
            if tsv.exists() and any(
                row.split("\t")[2:3] == [page_id]
                for row in tsv.read_text(encoding="utf-8").splitlines()
            ):
                raise ValueError("This page already has labels. Restore its local .labeling cache to edit it.")
            with Image.open(io.BytesIO(source)) as image:
                gray = np.asarray(ImageOps.exif_transpose(image).convert("L"))
            page = preprocess_page(gray)
            flat = page["flat"]
            boxes = [line["box"] for line in segment_lines(page)]
            if not boxes:
                raise ValueError("No lines found. Try a clearer or tighter photo.")
            state = {"photo_sha256": digest, "boxes": boxes, "skipped": [], "hints": {}}
            atomic_write(flat_path, png(flat))
            atomic_write(state_path, json.dumps(state).encode("utf-8"))
        return cls(folder, page_id, script, labeler, state, flat)

    def filename(self, index: int) -> str:
        return f"img/{self.page_id}_{index + 1:02d}.png"

    def crop(self, index: int) -> np.ndarray:
        x0, y0, x1, y1 = self.boxes[index]
        return self.flat[y0:y1, x0:x1]

    def next_pending(self, start: int = 0) -> int:
        return next(
            (i for i in range(start, len(self.boxes))
             if i not in self.labels and i not in self.state["skipped"]),
            len(self.boxes),
        )

    def read_tsv(self) -> list[str]:
        return self.tsv.read_text(encoding="utf-8").splitlines() if self.tsv.exists() else []

    @property
    def hints(self) -> dict:
        return self.state["hints"]

    def update_tsv(self, index: int, text: str | None) -> None:
        filename = self.filename(index)
        rows = self.read_tsv()
        positions = [i for i, row in enumerate(rows) if row.split("\t", 1)[0] == filename]
        if text is not None:
            row = "\t".join((filename, text, self.page_id, self.script, self.labeler))
            rows.insert(positions[0] if positions else len(rows), row)
            positions = [i + 1 for i in positions]
        for position in reversed(positions):
            del rows[position]
        atomic_write(self.tsv, "".join(row + "\n" for row in rows).encode("utf-8"))

    def write_state(self, **changes) -> None:
        state = {**self.state, **changes}
        atomic_write(self.state_path, json.dumps(state).encode("utf-8"))
        self.state = state

    def save(self, index: int, text: str) -> None:
        single_field(text, "Label")
        atomic_write(self.folder / self.filename(index), png(self.crop(index)))
        self.update_tsv(index, text)
        self.labels[index] = text

    def skip(self, index: int) -> None:
        if index not in self.state["skipped"]:
            self.write_state(skipped=[*self.state["skipped"], index])
        if index in self.labels:
            self.update_tsv(index, None)
            del self.labels[index]
        (self.folder / self.filename(index)).unlink(missing_ok=True)

    def hint(self, index: int, kind: str) -> None:
        if kind not in ("split", "merge"):
            raise ValueError("Choose split or merge.")
        key = str(index)
        hints = self.hints.get(key, [])
        if kind not in hints:
            self.write_state(hints={**self.hints, key: [*hints, kind]})


def main() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import ImageTk

    root = tk.Tk()
    root.title("UzReader line labeler")
    root.geometry("1080x380")
    root.minsize(620, 360)
    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)
    fields = ttk.Frame(frame)
    fields.pack(fill="x")
    photo, page_id, script, labeler = [tk.StringVar() for _ in range(4)]
    script.set("latin")
    for column, (label, variable) in enumerate((("Photo", photo), ("Page ID", page_id),
                                                ("Script", script), ("Labeler", labeler))):
        ttk.Label(fields, text=label).grid(row=0, column=column, sticky="w", padx=3)
        widget = (ttk.Combobox(fields, textvariable=variable, values=("latin", "cyrillic"),
                               state="readonly", width=10) if variable is script
                  else ttk.Entry(fields, textvariable=variable))
        widget.grid(row=1, column=column, sticky="ew", padx=3)
    fields.columnconfigure(0, weight=1)

    def choose_photo():
        path = filedialog.askopenfilename(title="Choose a page photo")
        if path:
            photo.set(path)

    ttk.Button(fields, text="Browse", command=choose_photo).grid(row=1, column=4)
    status = ttk.Label(frame, text="Choose a photo and open a page.")
    status.pack(anchor="w", pady=(10, 0))
    preview = ttk.Label(frame, anchor="center")
    preview.pack(fill="both", expand=True)
    entry = ttk.Entry(frame, font=("TkDefaultFont", 18))
    entry.pack(fill="x", pady=6)
    controls = ttk.Frame(frame)
    controls.pack(anchor="w")
    session = None
    index = 0
    buttons = {}

    def render_crop(event=None):
        preview.image = None
        preview.configure(image="")
        if session is None or index >= len(session.boxes):
            return
        image = Image.fromarray(session.crop(index))
        scale = min(4, max(1, preview.winfo_width() - 8) / image.width,
                    max(1, preview.winfo_height() - 8) / image.height)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                             Image.Resampling.BICUBIC)
        preview.image = ImageTk.PhotoImage(image)
        preview.configure(image=preview.image)

    def show():
        total = len(session.boxes) if session else 0
        active = index < total
        entry.configure(state="normal")
        entry.delete(0, "end")
        if active:
            entry.insert(0, session.labels.get(index, ""))
            entry.focus_set()
            tag = " · skipped" if index in session.state["skipped"] and index not in session.labels else ""
            hints = ", ".join(session.hints.get(str(index), []))
            if hints:
                tag += f" · hints: {hints}"
            status.configure(text=f"{session.page_id} · line {index + 1} / {total}{tag}")
        else:
            entry.configure(state="disabled")
            if session:
                status.configure(text=f"{session.page_id} · complete ({len(session.labels)} labeled / {total})")
        for name, button in buttons.items():
            enabled = index > 0 if name == "Back" else active
            button.configure(state="normal" if enabled else "disabled")
        root.after_idle(render_crop)

    def open_page():
        nonlocal session, index
        try:
            session = LabelPage.open(Path(photo.get()), page_id.get().strip(), script.get(), labeler.get())
            index = session.next_pending()
            show()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not open page", str(exc), parent=root)

    def act(action):
        nonlocal index
        if session is None:
            return "break"
        try:
            if action == "back" and index > 0:
                index -= 1
                show()
            elif index < len(session.boxes):
                if action == "save":
                    session.save(index, entry.get())
                elif action == "skip":
                    session.skip(index)
                elif action in ("split", "merge"):
                    session.hint(index, action)
                    status.configure(text=f"{session.page_id} · line {index + 1} · {action} hint saved")
                    return "break"
                index = session.next_pending()
                show()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Could not save change", str(exc), parent=root)
        return "break"

    ttk.Button(fields, text="Open page", command=open_page).grid(row=1, column=5)
    for name, action in (("Save (Enter)", "save"), ("Skip (Esc)", "skip"), ("Back", "back"),
                         ("Split hint", "split"), ("Merge hint", "merge")):
        buttons[name] = ttk.Button(controls, text=name, command=lambda a=action: act(a))
        buttons[name].pack(side="left", padx=(0, 6))
    root.bind("<Escape>", lambda event: act("skip"))
    root.bind("<Alt-Left>", lambda event: act("back"))
    entry.bind("<Return>", lambda event: act("save"))
    preview.bind("<Configure>", render_crop)
    show()
    root.mainloop()


if __name__ == "__main__":
    main()
