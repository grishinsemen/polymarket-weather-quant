"""Desktop traffic-light pre-flight checklist window (Tkinter, zero cmd.exe).

Uses check_all() from scripts/live_health.py as the single source of truth.
Launched by checker.bat via pythonw.exe so no console window appears.
"""

from __future__ import annotations

import os
import sys
import threading
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live_health as lh  # noqa: E402

# Palette (modern dark cockpit)
BG = "#10151c"
CARD = "#171e27"
CARD_BORDER = "#243040"
TEXT = "#e6edf3"
MUTED = "#7d8590"
ACCENT = "#38bdf8"

COLOUR_MAP = {
    lh.GREEN: "#22c55e",
    lh.YELLOW: "#f59e0b",
    lh.RED: "#ef4444",
    lh.GRAY: "#64748b",
}

CORE_NAMES = {
    "Backend API",
    "Operator pause OFF",
    "Active brain warmstarts",
    "Brain probabilities (active model)",
    "Strategy cycle (active strategy)",
    "Database readable",
}
SYS_NAMES = {"Backend memory"}


def _enable_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _dot(parent: tk.Widget, color: str, size: int = 12, bg: str = CARD) -> tk.Canvas:
    c = tk.Canvas(parent, width=size + 2, height=size + 2, bg=bg, highlightthickness=0)
    c.create_oval(1, 1, size + 1, size + 1, fill=color, outline="")
    return c


class PreFlightApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Weather Quant — Pre-Flight Check")
        self.configure(bg=BG)
        self.resizable(False, False)

        self.font_title = ("Segoe UI", 13, "bold")
        self.font_sub = ("Consolas", 9)
        self.font_sec = ("Segoe UI", 8, "bold")
        self.font_item = ("Segoe UI", 9)
        self.font_mono = ("Consolas", 9)
        self.font_btn = ("Segoe UI", 9, "bold")
        self.font_status = ("Segoe UI", 10, "bold")

        self.outer = tk.Frame(self, bg=BG, padx=18, pady=14)
        self.outer.pack(fill="both", expand=True)

        # Header
        hdr = tk.Frame(self.outer, bg=BG)
        hdr.pack(fill="x", pady=(0, 10))
        tk.Label(hdr, text="PRE-FLIGHT CHECK", font=self.font_title, fg=TEXT, bg=BG).pack(side="left")
        self.hdr_dot = _dot(hdr, "#64748b", size=12, bg=BG)
        self.hdr_dot.pack(side="right", padx=(8, 0))
        self.hdr_badge = tk.Label(hdr, text="CHECKING...", font=self.font_sec, fg=MUTED, bg=BG)
        self.hdr_badge.pack(side="right")

        self.sub_lbl = tk.Label(self.outer, text="Scanning live systems...", font=self.font_sub, fg=ACCENT, bg=BG, anchor="w")
        self.sub_lbl.pack(fill="x", pady=(0, 10))

        # Body container (replaced on refresh)
        self.body = tk.Frame(self.outer, bg=BG)
        self.body.pack(fill="both", expand=True)

        # Footer
        foot = tk.Frame(self.outer, bg=BG)
        foot.pack(fill="x", pady=(12, 0))
        self.summary_lbl = tk.Label(foot, text="", font=self.font_status, fg=MUTED, bg=BG, anchor="w")
        self.summary_lbl.pack(side="left")

        btn_close = tk.Button(
            foot,
            text="Close (Esc)",
            font=self.font_btn,
            fg=TEXT,
            bg="#263241",
            activebackground="#324154",
            activeforeground=TEXT,
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.destroy,
        )
        btn_close.pack(side="right")

        self.btn_refresh = tk.Button(
            foot,
            text="Refresh (R)",
            font=self.font_btn,
            fg=BG,
            bg=ACCENT,
            activebackground="#7dd3fc",
            activeforeground=BG,
            relief="flat",
            padx=12,
            pady=5,
            cursor="hand2",
            command=self.start_check,
        )
        self.btn_refresh.pack(side="right", padx=(0, 8))

        self.bind("<Escape>", lambda _e: self.destroy())
        self.bind("<Return>", lambda _e: self.destroy())
        self.bind("q", lambda _e: self.destroy())
        self.bind("Q", lambda _e: self.destroy())
        self.bind("r", lambda _e: self.start_check())
        self.bind("R", lambda _e: self.start_check())

        self._busy = False
        self._center()
        self.start_check()

    def _center(self) -> None:
        self.update_idletasks()
        w = self.winfo_reqwidth()
        h = self.winfo_reqheight()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 20)
        self.geometry(f"+{x}+{y}")

    def _make_card(self, title: str) -> tk.Frame:
        wrap = tk.Frame(self.body, bg=BG)
        wrap.pack(fill="x", pady=(0, 8))
        tk.Label(wrap, text=title, font=self.font_sec, fg=MUTED, bg=BG, anchor="w").pack(fill="x", pady=(0, 3))
        card = tk.Frame(wrap, bg=CARD, highlightbackground=CARD_BORDER, highlightthickness=1, padx=12, pady=8)
        card.pack(fill="x")
        return card

    def _add_row(self, parent: tk.Frame, name: str, colour: str, detail: str, *, mono: bool = False) -> None:
        hex_c = COLOUR_MAP.get(colour, "#64748b")
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=1)
        _dot(row, hex_c, size=10, bg=CARD).pack(side="left", padx=(0, 8))
        tk.Label(
            row,
            text=name,
            font=self.font_mono if mono else self.font_item,
            fg=TEXT,
            bg=CARD,
            anchor="w",
        ).pack(side="left")
        if detail:
            tk.Label(
                row,
                text=f"  {detail}",
                font=self.font_sub,
                fg=hex_c,
                bg=CARD,
                anchor="e",
            ).pack(side="right")

    def start_check(self) -> None:
        if self._busy:
            return
        self._busy = True
        self.btn_refresh.configure(state="disabled")
        self.hdr_badge.configure(text="CHECKING...", fg=MUTED)
        self._set_dot_color(self.hdr_dot, "#64748b")
        threading.Thread(target=self._run_worker, daemon=True).start()

    def _set_dot_color(self, canvas: tk.Canvas, hex_c: str) -> None:
        canvas.delete("all")
        canvas.create_oval(1, 1, 13, 13, fill=hex_c, outline="")

    def _run_worker(self) -> None:
        try:
            rows, model, strat = lh.check_all()
            err = None
        except Exception as exc:
            rows, model, strat, err = [], "", "", str(exc)
        self.after(0, lambda: self._render(rows, model, strat, err))

    def _render(self, rows, model: str, strat: str, err: str | None) -> None:
        self._busy = False
        self.btn_refresh.configure(state="normal")
        for w in self.body.winfo_children():
            w.destroy()

        if err:
            card = self._make_card("ERROR")
            self._add_row(card, f"Health check failed: {err}", lh.RED, "")
            self.hdr_badge.configure(text="FAIL", fg=COLOUR_MAP[lh.RED])
            self._set_dot_color(self.hdr_dot, COLOUR_MAP[lh.RED])
            self.summary_lbl.configure(text="Check error", fg=COLOUR_MAP[lh.RED])
            self._center()
            return

        self.sub_lbl.configure(text=f"{model or '?'}   |   {strat or '?'}")

        core_rows = [r for r in rows if r[0] in CORE_NAMES]
        nwp_rows = [r for r in rows if r[0].startswith("Direct NWP: ")]
        sys_rows = [r for r in rows if r[0] in SYS_NAMES]
        feed_rows = [
            r
            for r in rows
            if r[0] not in CORE_NAMES and r[0] not in SYS_NAMES and not r[0].startswith("Direct NWP: ")
        ]

        # Top two cards side-by-side (Core + Live Feeds)
        top = tk.Frame(self.body, bg=BG)
        top.pack(fill="x", pady=(0, 8))

        core_wrap = tk.Frame(top, bg=BG)
        core_wrap.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(core_wrap, text="CORE", font=self.font_sec, fg=MUTED, bg=BG, anchor="w").pack(fill="x", pady=(0, 3))
        core_card = tk.Frame(core_wrap, bg=CARD, highlightbackground=CARD_BORDER, highlightthickness=1, padx=12, pady=8)
        core_card.pack(fill="both", expand=True)
        for name, colour, detail in core_rows:
            self._add_row(core_card, name, colour, detail)

        feed_wrap = tk.Frame(top, bg=BG)
        feed_wrap.pack(side="left", fill="both", expand=True, padx=(6, 0))
        tk.Label(feed_wrap, text="LIVE FEEDS", font=self.font_sec, fg=MUTED, bg=BG, anchor="w").pack(fill="x", pady=(0, 3))
        feed_card = tk.Frame(feed_wrap, bg=CARD, highlightbackground=CARD_BORDER, highlightthickness=1, padx=12, pady=8)
        feed_card.pack(fill="both", expand=True)
        for name, colour, detail in feed_rows:
            self._add_row(feed_card, name, colour, detail)

        # Direct NWP (2 compact columns)
        if nwp_rows:
            ok_nwp = [(n.replace("Direct NWP: ", "", 1), c, d) for n, c, d in nwp_rows if c == lh.GREEN and not d]
            bad_nwp = [(n.replace("Direct NWP: ", "", 1), c, d) for n, c, d in nwp_rows if c != lh.GREEN or d]
            nwp_card = self._make_card(f"DIRECT NWP  ({len(ok_nwp)}/{len(nwp_rows)} OK)")
            for name, colour, detail in bad_nwp:
                self._add_row(nwp_card, name, colour, detail, mono=True)
            grid = tk.Frame(nwp_card, bg=CARD)
            grid.pack(fill="x")
            half = (len(ok_nwp) + 1) // 2
            for idx, (name, colour, _) in enumerate(ok_nwp):
                col = 0 if idx < half else 1
                row_i = idx if idx < half else idx - half
                cell = tk.Frame(grid, bg=CARD)
                cell.grid(row=row_i, column=col, sticky="w", padx=(0, 26), pady=1)
                _dot(cell, COLOUR_MAP[colour], size=9, bg=CARD).pack(side="left", padx=(0, 7))
                tk.Label(cell, text=name, font=self.font_mono, fg=TEXT, bg=CARD).pack(side="left")

        # System card
        if sys_rows:
            sys_card = self._make_card("SYSTEM")
            for name, colour, detail in sys_rows:
                self._add_row(sys_card, name, colour, detail)

        # Overall status
        reds = [n for n, c, _ in rows if c == lh.RED]
        yellows = [n for n, c, _ in rows if c == lh.YELLOW]
        greens = [n for n, c, _ in rows if c == lh.GREEN]
        if reds:
            sc = COLOUR_MAP[lh.RED]
            self.hdr_badge.configure(text=f"{len(reds)} FAIL", fg=sc)
            self._set_dot_color(self.hdr_dot, sc)
            self.summary_lbl.configure(text=f"{len(reds)} FAIL  |  {len(yellows)} WARN  |  {len(greens)} OK", fg=sc)
        elif yellows:
            sc = COLOUR_MAP[lh.YELLOW]
            self.hdr_badge.configure(text=f"{len(yellows)} WARN", fg=sc)
            self._set_dot_color(self.hdr_dot, sc)
            self.summary_lbl.configure(text=f"0 FAIL  |  {len(yellows)} WARN  |  {len(greens)} OK", fg=sc)
        else:
            sc = COLOUR_MAP[lh.GREEN]
            self.hdr_badge.configure(text="ALL GREEN", fg=sc)
            self._set_dot_color(self.hdr_dot, sc)
            self.summary_lbl.configure(text=f"ALL GREEN  ({len(greens)} OK)", fg=sc)

        self._center()


def main() -> int:
    _enable_dpi_awareness()
    app = PreFlightApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
