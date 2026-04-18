"""
gui_app.py — X-Ray Diagnosis GUI with Grad-CAM++ Visualisation
===============================================================
Layout
------
Top bar   : controls (Select / Diagnose / Clear / Save)
Left panel: Original X-ray  |  Grad-CAM++ Heatmap  (side-by-side)
Right panel: Diagnosis results + metrics
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import torch

from inference import XRayDiagnosisInference
from config import CHEST_XRAY_DISEASES, PATHS


# ============================================================
# Constants
# ============================================================
THUMB_H = 340          # display height of each image panel
BG_DARK  = "#1a1f2e"
BG_MID   = "#242938"
BG_CARD  = "#2d3347"
ACCENT   = "#5b7cfa"
ACCENT2  = "#e05c84"
TEXT_LT  = "#e8ecf4"
TEXT_DIM = "#7f8fa6"
GREEN    = "#4ade80"
ORANGE   = "#fb923c"


class XRayDiagnosisGUI:
    """GUI application for X-ray Diagnosis with Grad-CAM++ side-by-side view."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("X-Ray AI Diagnosis  |  Grad-CAM++ Visualiser")
        self.root.geometry("1320x800")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG_DARK)
        self.root.resizable(True, True)

        self.inference = None
        self.current_image_path = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Stored last results for Save button
        self._last_overlay = None
        self._last_original_rgb = None

        self._setup_styles()
        self._build_ui()
        self._load_model_async()

    # ------------------------------------------------------------------ #
    # Style helpers
    # ------------------------------------------------------------------ #

    def _setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TFrame",      background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure(
            "TLabel",
            background=BG_DARK, foreground=TEXT_LT,
            font=("Segoe UI", 10),
        )
        style.configure(
            "Title.TLabel",
            background=BG_DARK, foreground=TEXT_LT,
            font=("Segoe UI", 18, "bold"),
        )
        style.configure(
            "Sub.TLabel",
            background=BG_DARK,
            foreground=TEXT_DIM,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Accent.TButton",
            background=ACCENT, foreground="white",
            font=("Segoe UI", 10, "bold"),
            borderwidth=0, relief="flat",
        )
        style.map("Accent.TButton",
                  background=[("active", "#7091ff"), ("disabled", "#374068")])
        style.configure("TLabelframe",      background=BG_CARD, foreground=TEXT_DIM)
        style.configure("TLabelframe.Label", background=BG_CARD, foreground=ACCENT,
                        font=("Segoe UI", 9, "bold"))
        style.configure(
            "Treeview",
            background=BG_MID, foreground=TEXT_LT,
            rowheight=24, fieldbackground=BG_MID,
            font=("Segoe UI", 9),
        )
        style.configure("Treeview.Heading",
                        background=BG_CARD, foreground=ACCENT,
                        font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])

    # ------------------------------------------------------------------ #
    # UI builder
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        # ── Header ──────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=BG_MID, padx=20, pady=12)
        hdr.pack(fill=tk.X)

        tk.Label(
            hdr, text="🔬  X-Ray AI Diagnosis  |  Grad-CAM++ Explainability",
            font=("Segoe UI", 16, "bold"),
            bg=BG_MID, fg=TEXT_LT,
        ).pack(side=tk.LEFT)

        dev_text = f"Device: {self.device.type.upper()}"
        tk.Label(hdr, text=dev_text, bg=BG_MID, fg=TEXT_DIM,
                 font=("Segoe UI", 9)).pack(side=tk.RIGHT, padx=10)

        # ── Toolbar ─────────────────────────────────────────────────────
        toolbar = tk.Frame(self.root, bg=BG_DARK, pady=8, padx=16)
        toolbar.pack(fill=tk.X)

        btn_cfg = dict(
            bg=ACCENT, fg="white", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=14, pady=6, cursor="hand2",
            activebackground="#7091ff", activeforeground="white", bd=0,
        )

        self.btn_select = tk.Button(toolbar, text="📂  Select X-Ray",
                                    command=self.select_image, **btn_cfg)
        self.btn_select.pack(side=tk.LEFT, padx=4)

        self.btn_diagnose = tk.Button(toolbar, text="🔍  Diagnose + Grad-CAM",
                                      command=self.start_diagnose,
                                      state=tk.DISABLED, **btn_cfg)
        self.btn_diagnose.pack(side=tk.LEFT, padx=4)

        save_cfg = dict(btn_cfg)
        save_cfg["bg"] = "#3d5a80"
        save_cfg["activebackground"] = "#526f99"
        self.btn_save = tk.Button(toolbar, text="💾  Save Result",
                                  command=self.save_result,
                                  state=tk.DISABLED, **save_cfg)
        self.btn_save.pack(side=tk.LEFT, padx=4)

        clear_cfg = dict(btn_cfg)
        clear_cfg["bg"] = "#5a2d3a"
        clear_cfg["activebackground"] = "#7a3d50"
        tk.Button(toolbar, text="🗑  Clear", command=self.clear_all,
                  **clear_cfg).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="Ready — select an X-ray to begin.")
        tk.Label(toolbar, textvariable=self.status_var,
                 bg=BG_DARK, fg=ACCENT, font=("Segoe UI", 9, "italic")).pack(
            side=tk.RIGHT, padx=8)

        # ── Main content ────────────────────────────────────────────────
        content = tk.Frame(self.root, bg=BG_DARK, padx=10, pady=6)
        content.pack(fill=tk.BOTH, expand=True)

        # Left: image panels
        img_col = tk.Frame(content, bg=BG_DARK)
        img_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.orig_panel  = self._image_panel(img_col, "Original X-Ray", left=True)
        self.gcam_panel  = self._image_panel(img_col, "Grad-CAM++ Heatmap", left=False)

        # Right: results
        result_col = tk.Frame(content, bg=BG_DARK, width=320)
        result_col.pack(side=tk.RIGHT, fill=tk.Y)
        result_col.pack_propagate(False)

        self._build_results_panel(result_col)

    def _image_panel(self, parent, title: str, left: bool):
        """Create a labelled image display panel. Returns the tk.Label widget."""
        frame = ttk.LabelFrame(parent, text=title, padding=6)
        frame.pack(side=tk.LEFT if left else tk.RIGHT,
                   fill=tk.BOTH, expand=True, padx=4, pady=4)

        lbl = tk.Label(frame, text="No image", bg=BG_CARD, fg=TEXT_DIM,
                       width=34, height=19, relief="flat")
        lbl.pack(fill=tk.BOTH, expand=True)
        return lbl

    def _build_results_panel(self, parent):
        """Build the right-side diagnosis results panel."""
        # Primary diagnosis card
        card_diag = tk.Frame(parent, bg=BG_CARD, padx=12, pady=10,
                             relief="flat", bd=0)
        card_diag.pack(fill=tk.X, padx=4, pady=4)

        tk.Label(card_diag, text="PRIMARY DIAGNOSIS",
                 bg=BG_CARD, fg=TEXT_DIM, font=("Segoe UI", 8, "bold")).pack(anchor=tk.W)

        self.lbl_disease = tk.Label(card_diag, text="—",
                                    bg=BG_CARD, fg=TEXT_LT,
                                    font=("Segoe UI", 15, "bold"))
        self.lbl_disease.pack(anchor=tk.W, pady=(4, 0))

        self.lbl_conf = tk.Label(card_diag, text="",
                                 bg=BG_CARD, fg=ACCENT,
                                 font=("Segoe UI", 10))
        self.lbl_conf.pack(anchor=tk.W)

        # Confidence bar canvas
        tk.Label(card_diag, text="Confidence", bg=BG_CARD, fg=TEXT_DIM,
                 font=("Segoe UI", 8)).pack(anchor=tk.W, pady=(8, 2))
        self.bar_canvas = tk.Canvas(card_diag, height=14, bg=BG_MID,
                                    highlightthickness=0)
        self.bar_canvas.pack(fill=tk.X)

        # All predictions treeview
        pred_frame = ttk.LabelFrame(parent, text="All Predictions", padding=4)
        pred_frame.pack(fill=tk.X, padx=4, pady=4)

        self.tree = ttk.Treeview(pred_frame,
                                 columns=("Disease", "Confidence"),
                                 height=6, show="headings")
        self.tree.heading("Disease",    text="Disease")
        self.tree.heading("Confidence", text="Confidence")
        self.tree.column("Disease",     width=160, anchor=tk.W)
        self.tree.column("Confidence",  width=80,  anchor=tk.CENTER)

        sb = ttk.Scrollbar(pred_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        # Metrics card
        metrics_frame = ttk.LabelFrame(parent, text="Heatmap Metrics (XAI)", padding=8)
        metrics_frame.pack(fill=tk.X, padx=4, pady=4)

        self.lbl_metrics = tk.Label(metrics_frame, text="Run diagnosis to see metrics.",
                                    bg=BG_CARD, fg=TEXT_DIM,
                                    font=("Segoe UI", 9), justify=tk.LEFT,
                                    wraplength=280)
        self.lbl_metrics.pack(anchor=tk.W)
        self.lbl_metrics.configure(bg=BG_DARK)

        # Info footer
        info = tk.Frame(parent, bg=BG_DARK, padx=6, pady=6)
        info.pack(fill=tk.X, padx=4, side=tk.BOTTOM)
        tk.Label(info,
                 text="Left panel: original X-ray\nRight panel: Grad-CAM++ heatmap\n(red = high attention, blue = low)",
                 bg=BG_DARK, fg=TEXT_DIM, font=("Segoe UI", 8),
                 justify=tk.LEFT).pack(anchor=tk.W)

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #

    def _load_model_async(self):
        self._set_status("Loading model…")

        def _load():
            try:
                if not os.path.exists(PATHS["chest_model"]):
                    self.root.after(0, lambda: messagebox.showerror(
                        "Model Not Found",
                        f"No model at:\n{PATHS['chest_model']}\n\n"
                        "Please train first using run_training.py"
                    ))
                    self.root.after(0, lambda: self._set_status("Model not found."))
                    return

                self.inference = XRayDiagnosisInference(
                    PATHS["chest_model"],
                    xray_type="chest",
                    backbone="efficientnet_b3",
                )
                self.root.after(0, lambda: self._set_status("Model loaded. Select an X-ray."))
                self.root.after(0, lambda: self.btn_diagnose.config(state=tk.DISABLED))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Error", str(exc)))
                self.root.after(0, lambda: self._set_status(f"Load error: {exc}"))

        threading.Thread(target=_load, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Image selection
    # ------------------------------------------------------------------ #

    def select_image(self):
        path = filedialog.askopenfilename(
            title="Select X-Ray Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*"),
            ],
            initialdir=os.path.expanduser("~"),
        )
        if not path:
            return

        self.current_image_path = path
        self.clear_results()

        # Show original in left panel
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Cannot read image file.")
            return
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._display(self.orig_panel, rgb)

        # Reset right panel to placeholder
        self.gcam_panel.config(image="", text="Grad-CAM will appear here")

        self._set_status(f"Loaded: {os.path.basename(path)}")

        if self.inference:
            self.btn_diagnose.config(state=tk.NORMAL)
        else:
            self._set_status("Model still loading — please wait…")

    # ------------------------------------------------------------------ #
    # Diagnosis + Grad-CAM
    # ------------------------------------------------------------------ #

    def start_diagnose(self):
        if not self.current_image_path:
            messagebox.showwarning("No image", "Please select an X-ray first.")
            return
        if not self.inference:
            messagebox.showerror("Model not ready", "Model is still loading.")
            return

        self.btn_diagnose.config(state=tk.DISABLED)
        self.btn_select.config(state=tk.DISABLED)
        self._set_status("Generating Grad-CAM++ heatmap…")

        threading.Thread(target=self._run_diagnosis, daemon=True).start()

    def _run_diagnosis(self):
        try:
            # ---- Grad-CAM++ single-pass (deterministic — same image = same heatmap) ----
            result = self.inference.generate_gradcam(
                self.current_image_path,
                use_smooth=False,   # single-pass: 100% reproducible
                apply_mask=True,    # restrict to lung region
                alpha=0.45,
            )

            overlay   = result["overlay_rgb"]
            orig_rgb  = result["original_rgb"]
            heatmap   = result["heatmap_rgb"]
            label     = result["predicted_label"]
            metrics   = result["metrics"]

            # Also get full prediction with confidence bar
            pred = self.inference.predict(self.current_image_path)

            self._last_overlay      = overlay
            self._last_original_rgb = orig_rgb

            self.root.after(0, lambda: self._show_results(
                overlay, orig_rgb, heatmap, label, pred, metrics
            ))

        except Exception as exc:
            import traceback; traceback.print_exc()
            self.root.after(0, lambda: messagebox.showerror(
                "Error", f"Diagnosis failed:\n{exc}"
            ))
            self.root.after(0, lambda: self._set_status(f"Error: {exc}"))
        finally:
            self.root.after(0, lambda: self.btn_diagnose.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.btn_select.config(state=tk.NORMAL))

    def _show_results(self, overlay, orig_rgb, heatmap, label, pred, metrics):
        """Update ALL UI panels with results (runs on main thread)."""
        # ---- Image panels: original (already shown) + gradcam overlay ---
        self._display(self.orig_panel,  orig_rgb)
        self._display(self.gcam_panel,  overlay)

        # ---- Primary diagnosis card ----------------------------------
        conf = pred["primary_confidence"] * 100
        color = GREEN if conf > 80 else ORANGE
        self.lbl_disease.config(text=label, fg=color)
        self.lbl_conf.config(
            text=f"Confidence: {conf:.1f}%  "
                 + ("✅ Very High" if conf > 90 else "✓ High" if conf > 80
                    else "⚠ Moderate" if conf > 70 else "⚠ Low"),
            fg=color,
        )

        # Confidence bar
        self.bar_canvas.update_idletasks()
        bw = self.bar_canvas.winfo_width()
        self.bar_canvas.delete("all")
        bar_w = int(bw * conf / 100)
        self.bar_canvas.create_rectangle(0, 0, bar_w, 14, fill=color, outline="")

        # ---- All predictions treeview --------------------------------
        for row in self.tree.get_children():
            self.tree.delete(row)
        for p in pred["all_predictions"]:
            icon = "●" if p["percentage"] > 80 else "○"
            self.tree.insert("", tk.END,
                             values=(f"{icon} {p['disease']}",
                                     f"{p['percentage']:.1f}%"))

        # ---- Heatmap metrics ----------------------------------------
        lines = []
        if "IoU" in metrics:
            lines.append(f"IoU:              {metrics['IoU']:.4f}")
        if "Dice" in metrics:
            lines.append(f"Dice:             {metrics['Dice']:.4f}")
        if "PointingGame" in metrics:
            pg = "Hit ✓" if metrics["PointingGame"] else "Miss ✗"
            lines.append(f"Pointing Game:    {pg}")
        lines.append(f"Top-10% Energy:   {metrics.get('TopK_Energy_Ratio', 0):.4f}")
        lines.append(f"Sparsity:         {metrics.get('Sparsity', 0):.4f}")

        self.lbl_metrics.config(text="\n".join(lines), fg=TEXT_LT)
        self.btn_save.config(state=tk.NORMAL)
        self._set_status("Analysis complete.")

    # ------------------------------------------------------------------ #
    # Save result
    # ------------------------------------------------------------------ #

    def save_result(self):
        if self._last_overlay is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save Grad-CAM Result",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
        )
        if not path:
            return
        try:
            pred = self.inference.predict(self.current_image_path)
            from gradcam import save_gradcam_result
            save_gradcam_result(
                self._last_original_rgb,
                self._last_overlay,
                cv2.cvtColor(self._last_overlay, cv2.COLOR_RGB2BGR),
                pred["primary_diagnosis"],
                pred["primary_confidence"],
                path,
            )
            messagebox.showinfo("Saved", f"Result saved to:\n{path}")
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _display(self, panel_label: tk.Label, rgb_array: np.ndarray):
        """Resize numpy RGB array and show inside a panel label."""
        h, w = rgb_array.shape[:2]
        scale = THUMB_H / h
        new_w = int(w * scale)
        resized = cv2.resize(rgb_array, (new_w, THUMB_H))
        pil_img = Image.fromarray(resized)
        photo   = ImageTk.PhotoImage(pil_img)
        panel_label.config(image=photo, text="")
        panel_label.image = photo  # prevent GC

    def _set_status(self, msg: str):
        self.status_var.set(msg)

    def clear_results(self):
        self.lbl_disease.config(text="—", fg=TEXT_LT)
        self.lbl_conf.config(text="")
        self.bar_canvas.delete("all")
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.lbl_metrics.config(
            text="Run diagnosis to see metrics.", fg=TEXT_DIM
        )
        self._last_overlay = None
        self.btn_save.config(state=tk.DISABLED)

    def clear_all(self):
        self.current_image_path = None
        self._last_original_rgb = None
        self.orig_panel.config(image="", text="No image")
        self.orig_panel.image = None
        self.gcam_panel.config(image="", text="Grad-CAM will appear here")
        self.gcam_panel.image = None
        self.clear_results()
        self.btn_diagnose.config(state=tk.DISABLED)
        self._set_status("Cleared — select an X-ray to begin.")


# ============================================================
# Entry point
# ============================================================

def main():
    print("=" * 60)
    print("  X-Ray Diagnosis GUI  |  Grad-CAM++ Explainability")
    print("=" * 60)
    root = tk.Tk()
    app  = XRayDiagnosisGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
