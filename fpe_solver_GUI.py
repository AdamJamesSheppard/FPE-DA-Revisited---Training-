

from __future__ import annotations

import importlib.util
import logging
import queue
import sys
import threading
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from PIL import Image, ImageTk

    PIL_AVAILABLE = True
    RESAMPLE_FILTER = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
except ImportError:
    Image = None
    ImageTk = None
    PIL_AVAILABLE = False
    RESAMPLE_FILTER = None


APP_TITLE = "Fokker-Planck Solver Studio"
BASE_DIR = Path(__file__).resolve().parent
SOLVER_V3_PATH = BASE_DIR / "fpe_solver_prof-v3.py"

# Modern Brand Colors
BG_APP = "#F3F4F6"        # Light gray background
BG_CARD = "#FFFFFF"       # White cards
FG_PRIMARY = "#111827"    # Near black text
FG_MUTED = "#6B7280"      # Gray muted text
ACCENT_BLUE = "#1A73E8"   # Google Blue
ACCENT_HOVER = "#174EA6"  # Darker Blue
BG_HERO = "#0F172A"       # Dark slate for headers
FG_HERO = "#F8FAFC"       # White text for hero
BORDER_COLOR = "#E5E7EB"  # Subtle borders

def load_solver_module(solver_path: Path):
    solver_path = solver_path.resolve()
    module_name = f"fpe_solver_backend_{solver_path.stem.replace('-', '_')}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, solver_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load solver backend from {solver_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

@dataclass(slots=True)
class FieldSpec:
    key: str
    label: str
    kind: str
    default: object
    tooltip: str = ""

REQUIRED_BACKEND_SYMBOLS = ("FPEConfig", "FokkerPlanckSolver", "FPEVisualizer")
REQUIRED_VISUALIZER_METHODS = (
    "plot_performance_summary",
    "plot_run_configuration",
    "plot_marginals",
    "plot_projection_slices",
    "plot_pdf_support",
    "plot_moment_phase_map",
)

def validate_solver_backend(module) -> None:
    missing = [name for name in REQUIRED_BACKEND_SYMBOLS if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"Backend is missing required symbols: {', '.join(missing)}")

    config = module.FPEConfig()
    if not hasattr(config, "validate"):
        raise RuntimeError("Backend FPEConfig must define a validate() method.")

    visualizer = module.FPEVisualizer
    missing_visuals = [name for name in REQUIRED_VISUALIZER_METHODS if not hasattr(visualizer, name)]
    if missing_visuals:
        raise RuntimeError(f"Backend visualizer is missing methods: {', '.join(missing_visuals)}")

class TkQueueHandler(logging.Handler):
    def __init__(self, sink: queue.Queue[str]):
        super().__init__()
        self.sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        self.sink.put(self.format(record))

class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip_window = None
        if text:
            self.widget.bind("<Enter>", self.show_tip)
            self.widget.bind("<Leave>", self.hide_tip)

    def show_tip(self, event=None):
        if self.tip_window or not self.text:
            return
        x, y, cx, cy = self.widget.bbox("insert")
        x = x + self.widget.winfo_rootx() + 25
        y = y + cy + self.widget.winfo_rooty() + 25
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        
        label = tk.Label(tw, text=self.text, justify="left",
                         background="#1F2937", foreground="#FFFFFF",
                         relief="flat", font=("Segoe UI", 9), padx=8, pady=4)
        label.pack(ipadx=1)

    def hide_tip(self, event=None):
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None

class VisualExplorer(ttk.Frame):
    def __init__(self, master: ttk.Frame):
        super().__init__(master, padding=0, style="Card.TFrame")
        self._image_ref = None
        self._items: dict[str, tuple[Path | None, str, str]] = {}

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        rail = ttk.Frame(self, style="Card.TFrame")
        rail.grid(row=0, column=0, sticky="ns", padx=(0, 16))
        rail.rowconfigure(2, weight=1)
        ttk.Label(rail, text="Visual Explorer", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(rail, text="Browse generated figures.", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 10))

        self.visual_list = tk.Listbox(
            rail, width=28, height=16, activestyle="none",
            bg=BG_CARD, fg=FG_PRIMARY, selectbackground=ACCENT_BLUE,
            selectforeground="#ffffff", relief="flat", highlightthickness=1,
            highlightcolor=BORDER_COLOR, highlightbackground=BORDER_COLOR,
            font=("Segoe UI", 10)
        )
        self.visual_list.grid(row=2, column=0, sticky="ns")
        self.visual_list.bind("<<ListboxSelect>>", self._on_select)

        viewer = ttk.Frame(self, style="Card.TFrame")
        viewer.grid(row=0, column=1, sticky="nsew")
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(2, weight=1)

        self.title_var = tk.StringVar(value="No figure selected")
        self.desc_var = tk.StringVar(value="Run a simulation to populate the visual explorer.")
        ttk.Label(viewer, textvariable=self.title_var, style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(viewer, textvariable=self.desc_var, style="Muted.TLabel", wraplength=820).grid(row=1, column=0, sticky="w", pady=(4, 10))

        canvas_frame = ttk.Frame(viewer, style="Card.TFrame")
        canvas_frame.grid(row=2, column=0, sticky="nsew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, bg=BG_APP, highlightthickness=1, highlightbackground=BORDER_COLOR)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.canvas.yview)
        xscroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.canvas.xview)
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)

        self.placeholder = self.canvas.create_text(
            40, 40, anchor="nw", text="No figure loaded yet.",
            font=("Segoe UI", 12), fill=FG_MUTED
        )
        self.image_item = None

    def reset(self) -> None:
        self._items.clear()
        self.visual_list.delete(0, "end")
        self.title_var.set("No figure selected")
        self.desc_var.set("Run a simulation to populate the visual explorer.")
        self.canvas.delete("all")
        self.placeholder = self.canvas.create_text(
            40, 40, anchor="nw", text="No figure loaded yet.",
            font=("Segoe UI", 12), fill=FG_MUTED
        )
        self._image_ref = None

    def populate(self, items: list[tuple[str, Path | None, str]]) -> None:
        self.reset()
        for title, path, description in items:
            self._items[title] = (path, title, description)
            self.visual_list.insert("end", title)
        if items:
            self.visual_list.selection_set(0)
            self._show_selection(items[0][0])

    def _on_select(self, _event) -> None:
        selection = self.visual_list.curselection()
        if not selection:
            return
        title = self.visual_list.get(selection[0])
        self._show_selection(title)

    def _show_selection(self, title: str) -> None:
        path, _, description = self._items[title]
        self.title_var.set(title)
        self.desc_var.set(description)
        self.canvas.delete("all")

        if path is None or not path.exists():
            self.canvas.create_text(
                40, 40, anchor="nw", text=f"{title} was not generated.",
                font=("Segoe UI", 12), fill=FG_MUTED
            )
            self._image_ref = None
            return

        photo = tk.PhotoImage(file=str(path))
        self._image_ref = photo
        self.image_item = self.canvas.create_image(0, 0, anchor="nw", image=photo)
        self.canvas.configure(scrollregion=(0, 0, photo.width(), photo.height()))

class DashboardWindow(tk.Toplevel):
    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.withdraw()
        self.title("Results Dashboard")
        self.geometry("1500x980")
        self.minsize(1120, 760)
        self.configure(bg=BG_APP)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._items: list[tuple[str, Path | None, str]] = []
        self._run_history: list[Path] = []
        self._current_index = 0
        self._suspend_run_history_events = False
        self._suspend_visual_events = False
        self._selected_run_dir: Path | None = None
        self._pil_image = None
        self._image_ref = None
        self._gif_frames: list[Image.Image] = []
        self._gif_durations: list[int] = []
        self._gif_frame_index = 0
        self._gif_after_id: str | None = None
        self._fit_mode = tk.BooleanVar(value=True)
        self._zoom_text = tk.StringVar(value="Fit to window")
        self._title_var = tk.StringVar(value="No result selected")
        self._desc_var = tk.StringVar(value="Run a simulation to populate the dashboard.")
        self._meta_var = tk.StringVar(value="")
        self._count_var = tk.StringVar(value="0 visuals")

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main_view()
        self.bind("<Configure>", self._on_resize)

    def _build_sidebar(self) -> None:
        sidebar = tk.Frame(self, bg=BG_HERO, width=320)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.rowconfigure(4, weight=1)

        tk.Label(
            sidebar, text="Results Dashboard", bg=BG_HERO, fg=FG_HERO,
            font=("Segoe UI Semibold", 18), anchor="w"
        ).grid(row=0, column=0, sticky="ew", padx=20, pady=(24, 4))
        tk.Label(
            sidebar, text="Modern visual review for generated solver outputs.",
            bg=BG_HERO, fg="#94A3B8", font=("Segoe UI", 10), justify="left",
            anchor="w", wraplength=280
        ).grid(row=1, column=0, sticky="ew", padx=20)
        tk.Label(
            sidebar, textvariable=self._count_var, bg=BG_HERO, fg="#38BDF8",
            font=("Segoe UI Semibold", 10), anchor="w"
        ).grid(row=2, column=0, sticky="ew", padx=20, pady=(12, 16))

        tk.Label(
            sidebar, text="PREVIOUS RUNS", bg=BG_HERO, fg="#94A3B8",
            font=("Segoe UI Bold", 8), anchor="w"
        ).grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 6))

        history_shell = tk.Frame(sidebar, bg=BG_HERO)
        history_shell.grid(row=4, column=0, sticky="nsew", padx=16, pady=(0, 16))
        history_shell.rowconfigure(1, weight=1)
        history_shell.columnconfigure(0, weight=1)

        self.run_history_list = tk.Listbox(
            history_shell, activestyle="none", height=7, bg="#1E293B", fg="#F8FAFC",
            selectbackground=ACCENT_BLUE, selectforeground="#FFFFFF",
            relief="flat", borderwidth=0, highlightthickness=0, font=("Segoe UI", 9)
        )
        self.run_history_list.grid(row=1, column=0, sticky="nsew")
        self.run_history_list.bind("<<ListboxSelect>>", self._on_run_select)

        run_actions = tk.Frame(history_shell, bg=BG_HERO)
        run_actions.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Button(run_actions, text="Close Dashboard", command=self._on_close).pack(side="left")

        tk.Label(
            history_shell, text="CURRENT RUN VISUALS", bg=BG_HERO, fg="#94A3B8",
            font=("Segoe UI Bold", 8), anchor="w"
        ).grid(row=2, column=0, sticky="ew", pady=(16, 6))

        self.visual_list = tk.Listbox(
            history_shell, activestyle="none", bg="#1E293B", fg="#F8FAFC",
            selectbackground=ACCENT_BLUE, selectforeground="#FFFFFF",
            relief="flat", borderwidth=0, highlightthickness=0, font=("Segoe UI Semibold", 10)
        )
        self.visual_list.grid(row=3, column=0, sticky="nsew")
        self.visual_list.bind("<<ListboxSelect>>", self._on_select)

    def _build_main_view(self) -> None:
        content = tk.Frame(self, bg=BG_APP)
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1)

        top = tk.Frame(content, bg=BG_APP)
        top.grid(row=0, column=0, sticky="ew", padx=32, pady=(24, 12))
        top.columnconfigure(0, weight=1)

        tk.Label(
            top, textvariable=self._title_var, bg=BG_APP, fg=FG_PRIMARY,
            font=("Segoe UI Semibold", 22), anchor="w"
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            top, textvariable=self._desc_var, bg=BG_APP, fg=FG_MUTED,
            font=("Segoe UI", 11), anchor="w", justify="left", wraplength=900
        ).grid(row=1, column=0, sticky="w", pady=(4, 8))

        controls = tk.Frame(top, bg=BG_APP)
        controls.grid(row=0, column=1, rowspan=2, sticky="e")
        ttk.Button(controls, text="Previous", command=self.show_previous).pack(side="left")
        ttk.Button(controls, text="Next", command=self.show_next).pack(side="left", padx=8)
        ttk.Checkbutton(controls, text="Fit to window", variable=self._fit_mode, command=self._refresh_image).pack(side="left", padx=(8, 0))

        metrics = tk.Frame(content, bg=BG_APP)
        metrics.grid(row=1, column=0, sticky="ew", padx=32, pady=(0, 16))
        self.meta_card = tk.Label(
            metrics, textvariable=self._meta_var, bg=BG_CARD, fg=FG_MUTED,
            font=("Segoe UI", 10), justify="left", anchor="w",
            padx=16, pady=12, relief="flat", borderwidth=1, highlightbackground=BORDER_COLOR, highlightthickness=1
        )
        self.meta_card.pack(fill="x")

        canvas_shell = tk.Frame(content, bg=BG_CARD, bd=1, highlightbackground=BORDER_COLOR, highlightthickness=1)
        canvas_shell.grid(row=2, column=0, sticky="nsew", padx=32, pady=(0, 32))
        canvas_shell.columnconfigure(0, weight=1)
        canvas_shell.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_shell, bg=BG_CARD, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(canvas_shell, orient="vertical", command=self.canvas.yview)
        xscroll = ttk.Scrollbar(canvas_shell, orient="horizontal", command=self.canvas.xview)
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.canvas.create_text(
            50, 50, anchor="nw", text="No figure loaded yet.",
            font=("Segoe UI", 16), fill=FG_MUTED, tags=("placeholder",)
        )

    def _on_close(self) -> None:
        self._stop_gif_animation()
        self.withdraw()

    def populate(self, items: list[tuple[str, Path | None, str]], *, reveal: bool) -> None:
        self._items = items
        self._count_var.set(f"{sum(1 for _, p, _ in items if p is not None)} visuals available")
        self._suspend_visual_events = True
        self.visual_list.delete(0, "end")
        for title, _, _ in items:
            self.visual_list.insert("end", title)
        if items:
            self._current_index = 0
            self.visual_list.selection_clear(0, "end")
            self.visual_list.selection_set(0)
            self.show_index(0)
            if reveal:
                self.deiconify()
                self.lift()
        else:
            self._title_var.set("No result selected")
            self._desc_var.set("Run a simulation to populate the dashboard.")
            self._meta_var.set("")
            self._clear_canvas("No generated figures were found.")
        self._suspend_visual_events = False

    def populate_run_history(self, runs: list[Path], current_output_dir: Path | None) -> None:
        self._run_history = runs
        self._suspend_run_history_events = True
        self.run_history_list.delete(0, "end")
        selected_index = None
        resolved_current = current_output_dir.resolve() if current_output_dir is not None else None
        for index, run_dir in enumerate(runs):
            label = run_dir.name
            self.run_history_list.insert("end", label)
            if resolved_current is not None and run_dir.resolve() == resolved_current:
                selected_index = index
        if selected_index is not None:
            self.run_history_list.selection_set(selected_index)
            self.run_history_list.activate(selected_index)
            self._selected_run_dir = runs[selected_index].resolve()
        elif runs:
            self.run_history_list.selection_set(0)
            self.run_history_list.activate(0)
            self._selected_run_dir = runs[0].resolve()
        else:
            self._selected_run_dir = None
        self._suspend_run_history_events = False

    def _on_run_select(self, _event) -> None:
        if self._suspend_run_history_events:
            return
        selection = self.run_history_list.curselection()
        if not selection:
            return
        index = selection[0]
        run_dir = self._run_history[index]
        resolved_run = run_dir.resolve()
        if self._selected_run_dir is not None and resolved_run == self._selected_run_dir:
            return
        self._selected_run_dir = resolved_run
        if hasattr(self.master, "load_run_directory"):
            self.master.load_run_directory(run_dir, from_dashboard=True)

    def _on_select(self, _event) -> None:
        if self._suspend_visual_events:
            return
        selection = self.visual_list.curselection()
        if selection:
            self.show_index(selection[0])

    def show_index(self, index: int) -> None:
        if not self._items:
            return
        self._current_index = index % len(self._items)
        self.visual_list.selection_clear(0, "end")
        self.visual_list.selection_set(self._current_index)
        self.visual_list.activate(self._current_index)
        title, path, description = self._items[self._current_index]
        self._title_var.set(title)
        self._desc_var.set(description)
        self._meta_var.set(self._build_meta(path))
        self._load_image(path)

    def show_previous(self) -> None:
        if self._items:
            self.show_index(self._current_index - 1)

    def show_next(self) -> None:
        if self._items:
            self.show_index(self._current_index + 1)

    def _build_meta(self, path: Path | None) -> str:
        if path is None or not path.exists():
            return "Status: Not generated"
        stat = path.stat()
        size_mb = stat.st_size / 1024**2
        return f"File: {path.name}    |    Size: {size_mb:.2f} MB    |    Modified: {datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')}"

    def _load_image(self, path: Path | None) -> None:
        self._stop_gif_animation()
        if path is None or not path.exists():
            self._clear_canvas("This visual was not generated for the selected run.")
            return

        self.canvas.delete("all")
        if PIL_AVAILABLE:
            image = Image.open(path)
            if getattr(image, "is_animated", False) and path.suffix.lower() == ".gif":
                self._load_gif_frames(image)
                self._render_gif_frame()
                self._schedule_next_gif_frame()
            else:
                self._pil_image = image
                self._render_pil_image()
        else:
            photo = tk.PhotoImage(file=str(path))
            self._image_ref = photo
            self.canvas.create_image(0, 0, anchor="nw", image=photo)
            self.canvas.configure(scrollregion=(0, 0, photo.width(), photo.height()))
            self._zoom_text.set("Original size")

    def _load_gif_frames(self, image: Image.Image) -> None:
        self._pil_image = None
        self._gif_frames = []
        self._gif_durations = []
        self._gif_frame_index = 0

        frame_count = getattr(image, "n_frames", 1)
        for frame_index in range(frame_count):
            image.seek(frame_index)
            self._gif_frames.append(image.copy().convert("RGBA"))
            duration = int(image.info.get("duration", 100))
            self._gif_durations.append(max(duration, 40))

    def _render_gif_frame(self) -> None:
        if not self._gif_frames:
            return

        frame = self._gif_frames[self._gif_frame_index]
        if self._fit_mode.get():
            viewport_w = max(self.canvas.winfo_width() - 24, 200)
            viewport_h = max(self.canvas.winfo_height() - 24, 200)
            scale = min(viewport_w / frame.width, viewport_h / frame.height, 1.0)
            display_size = (max(1, int(frame.width * scale)), max(1, int(frame.height * scale)))
            display = frame.resize(display_size, RESAMPLE_FILTER)
            self._zoom_text.set(f"Animated fit view: {display_size[0]} x {display_size[1]}")
        else:
            display = frame
            self._zoom_text.set(f"Animated original: {frame.width} x {frame.height}")

        photo = ImageTk.PhotoImage(display)
        self._image_ref = photo
        self.canvas.delete("all")
        self.canvas.create_image(12, 12, anchor="nw", image=photo)
        self.canvas.configure(scrollregion=(0, 0, display.width + 24, display.height + 24))
        self._meta_var.set(self._build_meta_with_zoom())

    def _schedule_next_gif_frame(self) -> None:
        if not self._gif_frames or not self.winfo_exists() or not self.winfo_viewable():
            return
        delay = self._gif_durations[self._gif_frame_index]
        self._gif_after_id = self.after(delay, self._advance_gif_frame)

    def _advance_gif_frame(self) -> None:
        if not self._gif_frames or not self.winfo_exists() or not self.winfo_viewable():
            return
        self._gif_frame_index = (self._gif_frame_index + 1) % len(self._gif_frames)
        self._render_gif_frame()
        self._schedule_next_gif_frame()

    def _stop_gif_animation(self) -> None:
        if self._gif_after_id is not None:
            try:
                self.after_cancel(self._gif_after_id)
            except tk.TclError:
                pass
            self._gif_after_id = None
        self._gif_frames = []
        self._gif_durations = []
        self._gif_frame_index = 0

    def _render_pil_image(self) -> None:
        if self._pil_image is None:
            return

        image = self._pil_image
        if self._fit_mode.get():
            viewport_w = max(self.canvas.winfo_width() - 24, 200)
            viewport_h = max(self.canvas.winfo_height() - 24, 200)
            scale = min(viewport_w / image.width, viewport_h / image.height, 1.0)
            display_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            display = image.resize(display_size, RESAMPLE_FILTER)
            self._zoom_text.set(f"Fit view: {display_size[0]} x {display_size[1]}")
        else:
            display = image
            self._zoom_text.set(f"Original: {image.width} x {image.height}")

        photo = ImageTk.PhotoImage(display)
        self._image_ref = photo
        self.canvas.delete("all")
        self.canvas.create_image(12, 12, anchor="nw", image=photo)
        self.canvas.configure(scrollregion=(0, 0, display.width + 24, display.height + 24))
        self._meta_var.set(self._build_meta_with_zoom())

    def _clear_canvas(self, message: str) -> None:
        self._pil_image = None
        self._image_ref = None
        self._stop_gif_animation()
        self.canvas.delete("all")
        self.canvas.create_text(50, 50, anchor="nw", text=message, font=("Segoe UI", 14), fill=FG_MUTED)

    def _build_meta_with_zoom(self) -> str:
        selection = self._items[self._current_index][1] if self._items else None
        return self._build_meta(selection) + f"    |    View: {self._zoom_text.get()}"

    def _refresh_image(self) -> None:
        if not self.winfo_exists() or not self._items:
            return
        _, path, _ = self._items[self._current_index]
        self._load_image(path)

    def _on_resize(self, _event) -> None:
        if self.winfo_exists() and self.winfo_viewable() and self._fit_mode.get() and self._items:
            self.after_idle(self._refresh_image)

class FPEGuiApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1520x940")
        self.minsize(1260, 820)
        self.configure(bg=BG_APP)

        self.log_queue: queue.Queue[str] = queue.Queue()
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker_thread: threading.Thread | None = None
        self.current_output_dir: Path | None = None
        self.current_result = None
        self.dashboard = DashboardWindow(self)

        self._configure_style()
        self._build_layout()
        self._install_logging_bridge()
        self.after(120, self._poll_queues)

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        
        # Base settings
        style.configure(".", background=BG_APP, foreground=FG_PRIMARY, font=("Segoe UI", 10))
        
        # Frames
        style.configure("Card.TFrame", background=BG_CARD, relief="flat")
        style.configure("App.TFrame", background=BG_APP)
        style.configure("Hero.TFrame", background=BG_HERO)
        
        # LabelFrames (Panels)
        style.configure("Panel.TLabelframe", background=BG_CARD, borderwidth=1, relief="solid", bordercolor=BORDER_COLOR)
        style.configure("Panel.TLabelframe.Label", background=BG_CARD, foreground=FG_PRIMARY, font=("Segoe UI Semibold", 10))
        
        # Typography
        style.configure("HeroTitle.TLabel", background=BG_HERO, foreground=FG_HERO, font=("Segoe UI Semibold", 22))
        style.configure("HeroSub.TLabel", background=BG_HERO, foreground="#94A3B8", font=("Segoe UI", 11))
        style.configure("Section.TLabel", background=BG_CARD, foreground=FG_PRIMARY, font=("Segoe UI Semibold", 13))
        style.configure("Metric.TLabel", background=BG_CARD, foreground=FG_PRIMARY, font=("Consolas", 11))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
        
        # Status labels
        style.configure("BackendOk.TLabel", background=BG_CARD, foreground="#059669", font=("Segoe UI Semibold", 9))
        style.configure("BackendWarn.TLabel", background=BG_CARD, foreground="#D97706", font=("Segoe UI Semibold", 9))
        
        # Buttons
        style.configure("TButton", background=BG_CARD, foreground=FG_PRIMARY, font=("Segoe UI", 10), padding=(10, 6))
        style.map("TButton", background=[("active", "#F9FAFB"), ("pressed", "#E5E7EB")])
        
        style.configure("Accent.TButton", background=ACCENT_BLUE, foreground="#FFFFFF", padding=(14, 8), font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER), ("disabled", "#93C5FD")])

        # Inputs
        style.configure("TEntry", fieldbackground=BG_CARD, foreground=FG_PRIMARY, padding=(6, 4))
        style.configure("TCombobox", fieldbackground=BG_CARD, foreground=FG_PRIMARY, padding=(6, 4))

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=24, style="App.TFrame")
        root.pack(fill="both", expand=True)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)

        # Header card style
        header = ttk.Frame(root, style="Hero.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 20))
        
        # Inner padding for header
        header_inner = ttk.Frame(header, style="Hero.TFrame", padding=24)
        header_inner.pack(fill="both", expand=True)
        ttk.Label(header_inner, text=APP_TITLE, style="HeroTitle.TLabel").pack(anchor="w")
        ttk.Label(
            header_inner,
            text="A switchable solver workbench with live parameter control, backend validation and an embedded visual explorer.",
            style="HeroSub.TLabel",
        ).pack(anchor="w", pady=(4, 0))

        control_canvas = tk.Canvas(root, highlightthickness=0, bg=BG_APP, width=440)
        self.control_canvas = control_canvas
        control_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 24))
        scrollbar = ttk.Scrollbar(root, orient="vertical", command=control_canvas.yview)
        scrollbar.grid(row=1, column=0, sticky="nse", padx=(0, 2))
        self.control_frame = ttk.Frame(control_canvas, style="App.TFrame")
        self.control_frame.bind(
            "<Configure>",
            lambda event: control_canvas.configure(scrollregion=control_canvas.bbox("all")),
        )
        control_canvas.create_window((0, 0), window=self.control_frame, anchor="nw")
        control_canvas.configure(yscrollcommand=scrollbar.set)
        self.control_frame.bind("<Enter>", self._bind_control_scroll)
        self.control_frame.bind("<Leave>", self._unbind_control_scroll)

        right = ttk.Frame(root, style="App.TFrame")
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)

        self._build_controls(self.control_frame)
        self._build_summary(right)
        self._build_dashboard_card(right)
        self._build_log_panel(right)

    def _build_controls(self, parent: ttk.Frame) -> None:
        self.vars: dict[str, tk.Variable] = {}

        presets = ttk.LabelFrame(parent, text="Quick Presets", style="Panel.TLabelframe", padding=16)
        presets.pack(fill="x", pady=(0, 16))
        ttk.Label(presets, text="Start from a balanced setup, then tune the details below.", style="Muted.TLabel").pack(anchor="w", pady=(0, 12))
        preset_row = ttk.Frame(presets, style="Card.TFrame")
        preset_row.pack(fill="x")
        ttk.Button(preset_row, text="Coarse", command=lambda: self._apply_preset("coarse")).pack(side="left")
        ttk.Button(preset_row, text="Balanced", command=lambda: self._apply_preset("balanced")).pack(side="left", padx=8)
        ttk.Button(preset_row, text="Fine", command=lambda: self._apply_preset("fine")).pack(side="left")

        sections = [
            (
                "Lorenz Parameters",
                [
                    FieldSpec("sigma_L", "sigma", "float", 10.0, "Prandtl number"),
                    FieldSpec("rho_L", "rho", "float", 28.0, "Rayleigh number"),
                    FieldSpec("beta_L", "beta", "float", 8.0 / 3.0, "Geometric factor"),
                    FieldSpec("sigma_x", "noise sigma_x", "float", 0.3, "Noise intensity on X axis"),
                    FieldSpec("sigma_y", "noise sigma_y", "float", 0.3, "Noise intensity on Y axis"),
                    FieldSpec("sigma_z", "noise sigma_z", "float", 0.3, "Noise intensity on Z axis"),
                ],
            ),
            (
                "Domain",
                [
                    FieldSpec("x_min", "x min", "float", -22.0),
                    FieldSpec("x_max", "x max", "float", 22.0),
                    FieldSpec("y_min", "y min", "float", -32.0),
                    FieldSpec("y_max", "y max", "float", 32.0),
                    FieldSpec("z_min", "z min", "float", 0.0),
                    FieldSpec("z_max", "z max", "float", 52.0),
                    FieldSpec("m_x", "cells x", "int", 72, "Grid resolution along X"),
                    FieldSpec("m_y", "cells y", "int", 72, "Grid resolution along Y"),
                    FieldSpec("m_z", "cells z", "int", 60, "Grid resolution along Z"),
                ],
            ),
            (
                "Time and Ensemble",
                [
                    FieldSpec("dt", "dt", "float", 0.005, "Time step size"),
                    FieldSpec("T", "final time", "float", 2.0, "Total simulation time"),
                    FieldSpec("n_ens", "ensemble size", "int", 6000, "Number of particles for initial distribution"),
                    FieldSpec("warmup_dt", "warmup dt", "float", 0.005),
                    FieldSpec("warmup_steps", "warmup steps", "int", 400),
                    FieldSpec("seed", "random seed", "int", 42, "Seed for reproducible stochastic components"),
                ],
            ),
            (
                "Linear Solver",
                [
                    FieldSpec("solver_mode", "solver mode", "choice", "auto", "Auto selects Direct or Iterative based on size"),
                    FieldSpec("enable_gpu", "enable GPU", "bool", True, "Use CuPy if available"),
                    FieldSpec("matrix_dtype", "matrix dtype", "choice", "float32", "Precision of the sparse matrices"),
                    FieldSpec("direct_n_threshold", "direct threshold", "int", 250000),
                    FieldSpec("use_ilu_preconditioner", "use ILU", "bool", True),
                    FieldSpec("ilu_drop_tol", "ILU drop tol", "float", 1e-4),
                    FieldSpec("ilu_fill_factor", "ILU fill factor", "float", 10.0),
                    FieldSpec("gmres_restart", "GMRES restart", "int", 50),
                    FieldSpec("gmres_maxiter", "max iterations", "int", 200),
                    FieldSpec("linear_rtol", "relative tol", "float", 1e-6),
                    FieldSpec("linear_atol", "absolute tol", "float", 0.0),
                    FieldSpec("residual_interval", "residual interval", "int", 10),
                    FieldSpec("log_interval", "log interval", "int", 25),
                ],
            ),
            (
                "Output and Visuals",
                [
                    FieldSpec("store_every", "store every", "int", 10, "Save state every N steps"),
                    FieldSpec("max_history_frames", "max frames", "int", 240),
                    FieldSpec("support_threshold", "support threshold", "float", 5e-7),
                    FieldSpec("animation_quantile", "animation quantile", "float", 0.995),
                    FieldSpec("save_animation", "save animation", "bool", True, "Generate GIF on completion"),
                ],
            ),
        ]

        for title, fields in sections:
            frame = ttk.LabelFrame(parent, text=title, style="Panel.TLabelframe", padding=16)
            frame.pack(fill="x", pady=(0, 16))
            frame.columnconfigure(1, weight=1)
            for row, spec in enumerate(fields):
                lbl = ttk.Label(frame, text=spec.label, background=BG_CARD)
                lbl.grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
                widget = self._make_input_widget(frame, spec, row)
                widget.grid(row=row, column=1, sticky="ew", pady=6)

        actions = ttk.Frame(parent, style="App.TFrame")
        actions.pack(fill="x", pady=(8, 16))
        self.run_button = ttk.Button(actions, text="Run Simulation", style="Accent.TButton", command=self._start_run)
        self.run_button.pack(side="left", fill="x", expand=True)
        ttk.Button(actions, text="Load Outputs", command=self._reload_outputs).pack(side="left", padx=(8, 0))
        ttk.Button(actions, text="History", command=self._open_previous_run).pack(side="left", padx=(8, 0))

        status_frame = ttk.LabelFrame(parent, text="Execution", style="Panel.TLabelframe", padding=16)
        status_frame.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready to execute")
        ttk.Label(status_frame, textvariable=self.status_var, background=BG_CARD, wraplength=360).pack(anchor="w")
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate")
        self.progress.pack(fill="x", pady=(12, 0))

        backend_frame = ttk.LabelFrame(parent, text="Solver Backend", style="Panel.TLabelframe", padding=16)
        backend_frame.pack(fill="x", pady=(16, 0))
        backend_frame.columnconfigure(0, weight=1)
        self.solver_path_var = tk.StringVar(value=str(SOLVER_V3_PATH))
        ttk.Entry(backend_frame, textvariable=self.solver_path_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(backend_frame, text="Browse", command=self._browse_solver_file).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(backend_frame, text="Validate", command=self._validate_selected_backend).grid(row=0, column=2, padx=(8, 0))
        ttk.Label(
            backend_frame,
            text="Point this at any compatible solver file when you want to swap backends.",
            style="Muted.TLabel",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self.backend_status_var = tk.StringVar(value="Backend not yet validated.")
        self.backend_status_label = ttk.Label(backend_frame, textvariable=self.backend_status_var, style="BackendWarn.TLabel")
        self.backend_status_label.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

    def _make_input_widget(self, parent: ttk.Frame, spec: FieldSpec, row: int):
        widget = None
        if spec.kind == "bool":
            var = tk.BooleanVar(value=bool(spec.default))
            self.vars[spec.key] = var
            widget = ttk.Checkbutton(parent, variable=var)
        elif spec.kind == "choice":
            var = tk.StringVar(value=str(spec.default))
            self.vars[spec.key] = var
            values = ("auto", "direct", "gmres", "bicgstab") if spec.key == "solver_mode" else ("float32", "float64")
            widget = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        else:
            var = tk.StringVar(value=str(spec.default))
            self.vars[spec.key] = var
            widget = ttk.Entry(parent, textvariable=var)
            
        # Attach tooltip if defined in FieldSpec
        if spec.tooltip:
            ToolTip(widget, spec.tooltip)
            
        return widget

    def _apply_preset(self, name: str) -> None:
        presets = {
            "coarse": {"m_x": 36, "m_y": 36, "m_z": 28, "dt": 0.008, "T": 1.0, "n_ens": 2500, "solver_mode": "direct"},
            "balanced": {"m_x": 72, "m_y": 72, "m_z": 60, "dt": 0.005, "T": 2.0, "n_ens": 6000, "solver_mode": "auto"},
            "fine": {"m_x": 96, "m_y": 96, "m_z": 72, "dt": 0.004, "T": 2.5, "n_ens": 9000, "solver_mode": "gmres"},
        }
        for key, value in presets[name].items():
            self.vars[key].set(str(value))
        self.status_var.set(f"Applied the {name} preset.")

    def _build_summary(self, parent: ttk.Frame) -> None:
        summary = ttk.LabelFrame(parent, text="Run Summary", style="Panel.TLabelframe", padding=16)
        summary.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        summary.columnconfigure(1, weight=1)

        self.summary_vars = {
            "solver": tk.StringVar(value="Not run yet"),
            "grid": tk.StringVar(value="-"),
            "nnz": tk.StringVar(value="-"),
            "assembly": tk.StringVar(value="-"),
            "solve": tk.StringVar(value="-"),
            "backend": tk.StringVar(value=str(SOLVER_V3_PATH.name)),
            "output": tk.StringVar(value="-"),
        }

        labels = [
            ("Solver mode", "solver"),
            ("Grid dimensions", "grid"),
            ("Non-zero entries", "nnz"),
            ("Assembly time", "assembly"),
            ("Solve time", "solve"),
            ("Backend module", "backend"),
            ("Output path", "output"),
        ]
        for row, (label, key) in enumerate(labels):
            ttk.Label(summary, text=label, background=BG_CARD).grid(row=row, column=0, sticky="w", padx=(0, 24), pady=4)
            ttk.Label(summary, textvariable=self.summary_vars[key], style="Metric.TLabel").grid(row=row, column=1, sticky="w", pady=4)

    def _build_dashboard_card(self, parent: ttk.Frame) -> None:
        area = ttk.LabelFrame(parent, text="Visual Dashboard", style="Panel.TLabelframe", padding=16)
        area.grid(row=2, column=0, sticky="nsew")
        area.columnconfigure(0, weight=1)
        area.rowconfigure(1, weight=1)

        top = ttk.Frame(area, style="Card.TFrame")
        top.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        top.columnconfigure(0, weight=1)

        self.figure_count_var = tk.StringVar(value="No figures loaded")
        ttk.Label(top, text="Results are shown in a dedicated dashboard for easier review.", style="Section.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(top, textvariable=self.figure_count_var, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Button(top, text="Open Full Dashboard", command=self._open_dashboard).grid(row=0, column=1, rowspan=2, sticky="e")

        preview = ttk.Frame(area, style="Card.TFrame")
        preview.grid(row=1, column=0, sticky="nsew")
        preview.columnconfigure(0, weight=1)
        preview.rowconfigure(1, weight=1)
        self.preview_title_var = tk.StringVar(value="No preview available")
        self.preview_desc_var = tk.StringVar(value="Run a simulation and open the dashboard to browse large, readable visuals.")
        ttk.Label(preview, textvariable=self.preview_title_var, style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.preview_label = ttk.Label(preview, anchor="center", background=BG_APP)
        self.preview_label.grid(row=1, column=0, sticky="nsew")
        ttk.Label(preview, textvariable=self.preview_desc_var, style="Muted.TLabel", wraplength=720).grid(row=2, column=0, sticky="w", pady=(12, 0))
        self._preview_image_ref = None

    def _build_log_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text="Execution Log", style="Panel.TLabelframe", padding=12)
        panel.grid(row=3, column=0, sticky="ew", pady=(16, 0))
        self.log_text = tk.Text(
            panel, height=9, bg="#1E293B", fg="#F8FAFC",
            insertbackground="#F8FAFC", relief="flat", wrap="word",
            font=("Consolas", 9), padx=8, pady=8
        )
        self.log_text.pack(fill="both", expand=True)

    def _install_logging_bridge(self) -> None:
        handler = TkQueueHandler(self.log_queue)
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        solver_logger = logging.getLogger("fpe_solver")
        solver_logger.setLevel(logging.INFO)
        solver_logger.addHandler(handler)
        solver_logger.propagate = False
        self._solver_log_handler = handler
        self.refresh_run_history()

    def _poll_queues(self) -> None:
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self.log_text.insert("end", message + "\n")
            self.log_text.see("end")

        while True:
            try:
                tag, payload = self.result_queue.get_nowait()
            except queue.Empty:
                break

            if tag == "success":
                self._finish_run(payload)
            elif tag == "error":
                self._fail_run(payload)

        self.after(120, self._poll_queues)

    def _collect_config(self):
        try:
            solver_path = Path(self.solver_path_var.get()).expanduser()
            if not solver_path.exists():
                raise FileNotFoundError(f"Solver file not found: {solver_path}")
            if solver_path.suffix != ".py":
                raise ValueError("Solver backend must be a Python file.")

            solver_module = load_solver_module(solver_path)
            validate_solver_backend(solver_module)

            config_kwargs = dict(
                sigma_L=float(self.vars["sigma_L"].get()),
                rho_L=float(self.vars["rho_L"].get()),
                beta_L=float(self.vars["beta_L"].get()),
                sigma_x=float(self.vars["sigma_x"].get()),
                sigma_y=float(self.vars["sigma_y"].get()),
                sigma_z=float(self.vars["sigma_z"].get()),
                x_range=(float(self.vars["x_min"].get()), float(self.vars["x_max"].get())),
                y_range=(float(self.vars["y_min"].get()), float(self.vars["y_max"].get())),
                z_range=(float(self.vars["z_min"].get()), float(self.vars["z_max"].get())),
                m_x=int(self.vars["m_x"].get()),
                m_y=int(self.vars["m_y"].get()),
                m_z=int(self.vars["m_z"].get()),
                dt=float(self.vars["dt"].get()),
                T=float(self.vars["T"].get()),
                n_ens=int(self.vars["n_ens"].get()),
                warmup_dt=float(self.vars["warmup_dt"].get()),
                warmup_steps=int(self.vars["warmup_steps"].get()),
                seed=int(self.vars["seed"].get()),
                enable_gpu=bool(self.vars["enable_gpu"].get()),
                solver_mode=str(self.vars["solver_mode"].get()),
                direct_n_threshold=int(self.vars["direct_n_threshold"].get()),
                use_ilu_preconditioner=bool(self.vars["use_ilu_preconditioner"].get()),
                ilu_drop_tol=float(self.vars["ilu_drop_tol"].get()),
                ilu_fill_factor=float(self.vars["ilu_fill_factor"].get()),
                gmres_restart=int(self.vars["gmres_restart"].get()),
                gmres_maxiter=int(self.vars["gmres_maxiter"].get()),
                linear_rtol=float(self.vars["linear_rtol"].get()),
                linear_atol=float(self.vars["linear_atol"].get()),
                residual_interval=int(self.vars["residual_interval"].get()),
                log_interval=int(self.vars["log_interval"].get()),
                matrix_dtype=str(self.vars["matrix_dtype"].get()),
                store_every=int(self.vars["store_every"].get()),
                max_history_frames=int(self.vars["max_history_frames"].get()),
                support_threshold=float(self.vars["support_threshold"].get()),
                animation_quantile=float(self.vars["animation_quantile"].get()),
                output_dir=BASE_DIR / "gui_runs" / datetime.now().strftime("%Y%m%d-%H%M%S"),
            )
            return solver_path, config_kwargs
        except Exception as exc:
            raise ValueError(f"Invalid parameter set: {exc}") from exc

    def _start_run(self) -> None:
        if self.worker_thread and self.worker_thread.is_alive():
            return

        try:
            solver_path, config_kwargs = self._collect_config()
        except Exception as exc:
            messagebox.showerror("Configuration Error", str(exc), parent=self)
            return

        self.run_button.state(["disabled"])
        self.progress.start(10)
        self.status_var.set("Running solver...")
        self.log_text.delete("1.0", "end")
        self.current_output_dir = Path(config_kwargs["output_dir"])
        self.current_result = None
        self.figure_count_var.set("Run in progress...")
        self.preview_title_var.set("Run in progress")
        self.preview_desc_var.set("The dashboard will update automatically when results are ready.")
        self.preview_label.configure(image="", text="Generating visuals...", compound="center")
        self._preview_image_ref = None

        self.worker_thread = threading.Thread(target=self._run_worker, args=(solver_path, config_kwargs), daemon=True)
        self.worker_thread.start()

    def _run_worker(self, solver_path: Path, config_kwargs: dict) -> None:
        try:
            solver_module = load_solver_module(solver_path)
            cfg = solver_module.FPEConfig(**config_kwargs)
            cfg.validate()
            solver = solver_module.FokkerPlanckSolver(cfg)
            visualizer = solver_module.FPEVisualizer(solver)
            result = solver.run()
            visualizer.plot_performance_summary(result)
            visualizer.plot_run_configuration()
            visualizer.plot_marginals(result.history[0], result.final_density)
            visualizer.plot_projection_slices(result.history[0], result.final_density)
            visualizer.plot_pdf_support(result.history[0], result.final_density)
            visualizer.plot_moment_phase_map(result.diagnostics)
            if bool(self.vars["save_animation"].get()):
                visualizer.save_animation(result.history, result.history_times)
            self.result_queue.put(("success", (solver_path, cfg, result)))
        except Exception:
            self.result_queue.put(("error", traceback.format_exc()))

    def _finish_run(self, payload) -> None:
        solver_path, cfg, result = payload
        self.current_result = result
        self.progress.stop()
        self.run_button.state(["!disabled"])
        self.status_var.set("Run completed successfully.")

        self.summary_vars["solver"].set(result.solver_mode_used)
        self.summary_vars["grid"].set(f"{cfg.m_x} x {cfg.m_y} x {cfg.m_z} ({cfg.m_x * cfg.m_y * cfg.m_z:,} cells)")
        self.summary_vars["nnz"].set(f"{result.nnz:,}")
        self.summary_vars["assembly"].set(f"{result.assembly_seconds:.2f} s")
        self.summary_vars["solve"].set(f"{result.solve_seconds:.2f} s")
        self.summary_vars["backend"].set(str(solver_path))
        self.summary_vars["output"].set(str(cfg.output_dir))
        self._load_images(cfg.output_dir, reveal_dashboard=True)
        self._set_backend_status(f"Validated backend: {solver_path.name}", ok=True)
        self.refresh_run_history()

    def _fail_run(self, trace_text: str) -> None:
        self.progress.stop()
        self.run_button.state(["!disabled"])
        self.status_var.set("Run failed. See log for details.")
        self.log_text.insert("end", trace_text + "\n")
        self.log_text.see("end")
        messagebox.showerror("Solver Error", "The run failed. Full traceback has been added to the log.", parent=self)

    def _load_images(self, output_dir: Path, *, reveal_dashboard: bool) -> None:
        descriptions = {
            "performance_dashboard.png": "Solver performance, conservation and statistical diagnostics.",
            "run_configuration.png": "A styled overview of every configuration setting used for the run.",
            "marginals_comparison.png": "Initial and final 1D marginals across x, y and z.",
            "projection_slices.png": "Log-scaled XY, XZ and YZ projections for initial and final densities.",
            "pdf_support_3d.png": "3D support of the probability density field.",
            "moment_phase_map.png": "Reduced-state diagnostic maps from frame moments and entropy.",
            "fpe_cinematic.gif": "Animated evolution of the probability density through time.",
        }
        items = []
        for file_name, description in descriptions.items():
            image_path = output_dir / file_name
            title = file_name.replace(".png", "").replace("_", " ").title()
            title = title.replace(".Gif", " Animation")
            items.append((title, image_path if image_path.exists() else None, description))
        self.dashboard.populate(items, reveal=reveal_dashboard)
        self.dashboard.populate_run_history(self._discover_run_directories(), output_dir)
        available = sum(1 for _, path, _ in items if path is not None)
        self.figure_count_var.set(f"{available} figures loaded from {output_dir.name}")
        self._set_preview(items)
        if available and reveal_dashboard:
            self._open_dashboard()

    def _reload_outputs(self) -> None:
        if self.current_output_dir and self.current_output_dir.exists():
            self._load_images(self.current_output_dir, reveal_dashboard=True)
            self.status_var.set("Reloaded outputs from the latest run.")
        else:
            messagebox.showinfo("No Outputs", "There is no completed run to reload yet.", parent=self)

    def _open_previous_run(self) -> None:
        runs = self._discover_run_directories()
        if not runs:
            messagebox.showinfo("No Previous Runs", "No saved run folders were found in gui_runs yet.", parent=self)
            return
        self.refresh_run_history()
        self.status_var.set("Choose a saved run from the dashboard history list.")
        self._open_dashboard()

    def _browse_solver_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title="Select Solver Backend",
            initialdir=str(BASE_DIR),
            filetypes=[("Python files", "*.py"), ("All files", "*.*")],
        )
        if path:
            self.solver_path_var.set(path)
            self._set_backend_status("Backend path changed. Validate before running if you want a compatibility check.", ok=False)

    def _validate_selected_backend(self) -> None:
        try:
            solver_path = Path(self.solver_path_var.get()).expanduser()
            solver_module = load_solver_module(solver_path)
            validate_solver_backend(solver_module)
            self._set_backend_status(f"Backend OK: {solver_path.name}", ok=True)
            self.status_var.set("Backend validation passed.")
        except Exception as exc:
            self._set_backend_status(f"Backend validation failed: {exc}", ok=False)
            messagebox.showerror("Backend Validation Failed", str(exc), parent=self)

    def _set_backend_status(self, message: str, ok: bool) -> None:
        self.backend_status_var.set(message)
        self.backend_status_label.configure(style="BackendOk.TLabel" if ok else "BackendWarn.TLabel")

    def _discover_run_directories(self) -> list[Path]:
        runs_root = BASE_DIR / "gui_runs"
        if not runs_root.exists():
            return []
        return sorted((path for path in runs_root.iterdir() if path.is_dir()), reverse=True)

    def refresh_run_history(self) -> None:
        self.dashboard.populate_run_history(self._discover_run_directories(), self.current_output_dir)

    def load_run_directory(self, output_dir: Path, from_dashboard: bool = False) -> None:
        if not output_dir.exists():
            if not from_dashboard:
                messagebox.showerror("Folder Not Found", f"Selected folder does not exist:\n{output_dir}", parent=self)
            return
        resolved_output = output_dir.resolve()
        if self.current_output_dir is not None and self.current_output_dir.resolve() == resolved_output:
            return
        self.current_output_dir = output_dir
        self._load_images(output_dir, reveal_dashboard=not from_dashboard)
        self.summary_vars["output"].set(str(output_dir))
        self.status_var.set(f"Loaded visuals from run: {output_dir.name}")

    def _set_preview(self, items: list[tuple[str, Path | None, str]]) -> None:
        preferred = next((item for item in items if item[1] is not None), None)
        if preferred is None:
            self.preview_title_var.set("No preview available")
            self.preview_desc_var.set("No generated figures were found for this run.")
            self.preview_label.configure(image="", text="No preview available", compound="center")
            self._preview_image_ref = None
            return

        title, path, description = preferred
        self.preview_title_var.set(title)
        self.preview_desc_var.set(description)
        if path is None or not path.exists():
            self.preview_label.configure(image="", text="Preview unavailable", compound="center")
            self._preview_image_ref = None
            return

        if PIL_AVAILABLE:
            image = Image.open(path)
            image.thumbnail((840, 440), RESAMPLE_FILTER)
            photo = ImageTk.PhotoImage(image)
        else:
            photo = tk.PhotoImage(file=str(path))
        self._preview_image_ref = photo
        self.preview_label.configure(image=photo, text="")

    def _open_dashboard(self) -> None:
        if self.dashboard.state() == "withdrawn":
            self.dashboard.deiconify()
        self.dashboard.lift()

    def _bind_control_scroll(self, _event=None) -> None:
        self.control_canvas.bind_all("<MouseWheel>", self._on_control_mousewheel)
        self.control_canvas.bind_all("<Button-4>", self._on_control_mousewheel_linux)
        self.control_canvas.bind_all("<Button-5>", self._on_control_mousewheel_linux)

    def _unbind_control_scroll(self, _event=None) -> None:
        self.control_canvas.unbind_all("<MouseWheel>")
        self.control_canvas.unbind_all("<Button-4>")
        self.control_canvas.unbind_all("<Button-5>")

    def _on_control_mousewheel(self, event) -> None:
        if event.delta == 0:
            return
        direction = -1 if event.delta > 0 else 1
        self.control_canvas.yview_scroll(direction, "units")

    def _on_control_mousewheel_linux(self, event) -> None:
        if event.num == 4:
            self.control_canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.control_canvas.yview_scroll(1, "units")

def main() -> None:
    app = FPEGuiApp()
    app.mainloop()

if __name__ == "__main__":
    main()
