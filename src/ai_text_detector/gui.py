"""English Tkinter interface for interactive text classification."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from pathlib import Path

from .file_io import read_text_file
from .predictor import TextPredictor


class DetectorApp:
    def __init__(self, root: tk.Tk, predictor: TextPredictor) -> None:
        self.root = root
        self.predictor = predictor
        self.last_prediction = None
        self.last_text = ""
        root.title("AI Text Detector")
        root.geometry("860x650")
        root.minsize(680, 520)

        outer = ttk.Frame(root, padding=18)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(outer, text="AI Text Detector", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="Paste text or open a .txt / .docx file, then run the classifier.",
        ).pack(anchor="w", pady=(4, 12))

        self.text_box = scrolledtext.ScrolledText(
            outer, height=18, wrap=tk.WORD, font=("Segoe UI", 10), undo=True
        )
        self.text_box.pack(fill=tk.BOTH, expand=True)

        actions = ttk.Frame(outer)
        actions.pack(fill=tk.X, pady=12)
        ttk.Button(actions, text="Open file", command=self.open_file).pack(side=tk.LEFT)
        ttk.Button(actions, text="Classify text", command=self.classify).pack(side=tk.LEFT, padx=8)
        ttk.Button(actions, text="Clear", command=self.clear).pack(side=tk.LEFT)
        ttk.Button(actions, text="Save result", command=self.save_result).pack(side=tk.RIGHT)

        self.result_var = tk.StringVar(value="No classification has been run yet.")
        self.result_label = ttk.Label(outer, textvariable=self.result_var, font=("Segoe UI", 12, "bold"))
        self.result_label.pack(anchor="w", pady=(2, 8))

        self.warning_var = tk.StringVar(
            value="Important: this model cannot prove who wrote a text. Review results independently."
        )
        ttk.Label(outer, textvariable=self.warning_var, wraplength=800).pack(anchor="w")

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open text file",
            filetypes=[("Supported files", "*.txt *.docx"), ("Text files", "*.txt"), ("Word documents", "*.docx")],
        )
        if not path:
            return
        try:
            text = read_text_file(path)
        except Exception as exc:
            messagebox.showerror("Could not open file", str(exc))
            return
        self.text_box.delete("1.0", tk.END)
        self.text_box.insert("1.0", text)
        self.result_var.set(f"Loaded: {Path(path).name}")
        self.last_prediction = None

    def classify(self) -> None:
        text = self.text_box.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Text required", "Enter or open some text first.")
            return
        try:
            prediction = self.predictor.predict(text)
        except Exception as exc:
            messagebox.showerror("Classification failed", str(exc))
            return

        self.last_text = text
        self.last_prediction = prediction
        if prediction.label == 1:
            colour = "#9b2c2c"
        else:
            colour = "#276749"
        self.result_label.configure(foreground=colour)
        if prediction.ai_probability is None or prediction.human_probability is None:
            details = "Probability scores are unavailable for this model."
        else:
            details = (
                f"AI-generated score: {prediction.ai_probability:.1%} | "
                f"Human-written score: {prediction.human_probability:.1%}"
            )
        self.result_var.set(f"Model output: {prediction.label_name}  —  {details}")

    def clear(self) -> None:
        self.text_box.delete("1.0", tk.END)
        self.result_var.set("No classification has been run yet.")
        self.result_label.configure(foreground="")
        self.last_prediction = None
        self.last_text = ""

    def save_result(self) -> None:
        if self.last_prediction is None:
            messagebox.showwarning("No result", "Classify a text before saving a result.")
            return
        path = filedialog.asksaveasfilename(
            title="Save classification result",
            defaultextension=".txt",
            initialfile="ai_text_detector_result.txt",
            filetypes=[("Text files", "*.txt")],
        )
        if not path:
            return
        p = self.last_prediction
        content = [
            "AI Text Detector result",
            "=" * 24,
            f"Model output: {p.label_name}",
            f"Human-written score: {p.human_probability:.6f}" if p.human_probability is not None else "Human-written score: unavailable",
            f"AI-generated score: {p.ai_probability:.6f}" if p.ai_probability is not None else "AI-generated score: unavailable",
            "",
            "Warning: a classifier score is not proof of authorship.",
            "",
            "Input text:",
            self.last_text,
        ]
        try:
            Path(path).write_text("\n".join(content), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        messagebox.showinfo("Saved", f"Result saved to {path}")


def run_gui(model_path: str | Path) -> None:
    predictor = TextPredictor(model_path)
    root = tk.Tk()
    DetectorApp(root, predictor)
    root.mainloop()
