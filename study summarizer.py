"""
Study Material Summarizer — GUI
Builds on your notebook code with improved TF-IDF scoring + tkinter GUI.

Install:
    pip install nltk

Run:
    python study_summarizer_gui.py
"""

import tkinter as tk
from tkinter import scrolledtext, messagebox, filedialog
import threading
import math
from collections import defaultdict

import nltk
for pkg in ("punkt", "punkt_tab", "stopwords"):
    nltk.download(pkg, quiet=True)

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))

# ── Improved summarization (your notebook code + TF-IDF upgrade) ───────────────

def get_word_freq(text: str) -> dict:
    """Term frequency — same logic as your notebook, filters stopwords."""
    freq = defaultdict(int)
    for word in word_tokenize(text.lower()):
        if word.isalnum() and word not in STOP_WORDS and len(word) > 2:
            freq[word] += 1
    return freq

def score_sentences_tfidf(sentences: list, text: str) -> dict:
    """
    Improvement over plain TF scoring in your notebook:
    - Weights each term by IDF (penalises words that appear in every sentence)
    - Adds a small position boost for the first and last sentences
    Returns {sentence: score}
    """
    N = len(sentences)
    tf = get_word_freq(text)

    # document frequency per word (how many sentences contain it)
    df = defaultdict(int)
    for sent in sentences:
        seen = set()
        for word in word_tokenize(sent.lower()):
            if word.isalnum() and word not in STOP_WORDS and word not in seen:
                df[word] += 1
                seen.add(word)

    idf = {w: math.log((N + 1) / (df[w] + 1)) + 1 for w in df}

    scores = defaultdict(float)
    for i, sent in enumerate(sentences):
        words = [w for w in word_tokenize(sent.lower())
                 if w.isalnum() and w not in STOP_WORDS]
        if not words:
            continue
        score = sum(tf[w] * idf.get(w, 1.0) for w in words) / len(words)
        if i == 0 or i == N - 1:       # position bias
            score *= 1.25
        scores[sent] = score

    return scores

def run_summary(text: str, mode: str, n: int) -> str:
    sentences = sent_tokenize(text.strip())
    if not sentences:
        return ""
    n = max(1, min(n, len(sentences)))

    scores = score_sentences_tfidf(sentences, text)

    if mode == "summary":
        top = sorted(scores, key=scores.get, reverse=True)[:n]
        top = [s for s in sentences if s in top]   # restore order
        return " ".join(top)

    elif mode == "bullets":
        top = sorted(scores, key=scores.get, reverse=True)[:n]
        top = [s for s in sentences if s in top]
        return "\n".join(f"•  {s}" for s in top)

    elif mode == "qa":
        top = sorted(scores, key=scores.get, reverse=True)[:n]
        top = [s for s in sentences if s in top]
        pairs = []
        for sent in top:
            words = [w for w in word_tokenize(sent.lower())
                     if w.isalnum() and w not in STOP_WORDS and len(w) > 3]
            key = words[0].capitalize() if words else "this concept"
            pairs.append(f"Q:  What is {key}?\nA:  {sent}")
        return "\n\n".join(pairs)

    elif mode == "simple":
        # prefer shorter sentences (easier to understand)
        ordered = sorted(sentences, key=lambda s: len(s.split()))
        chosen = ordered[:n]
        order_map = {s: i for i, s in enumerate(sentences)}
        chosen.sort(key=lambda s: order_map[s])
        return " ".join(chosen)

    return ""

def word_count(text: str) -> int:
    return len(text.split()) if text.strip() else 0

# ── Colour tokens ──────────────────────────────────────────────────────────────

C = {
    "bg":      "#F4F2ED",
    "surface": "#FFFFFF",
    "border":  "#DDD9D0",
    "accent":  "#1B4332",
    "accent2": "#40916C",
    "text":    "#18181B",
    "muted":   "#6B6B68",
    "hilight": "#D8F3DC",
    "btn":     "#1B4332",
    "btn_txt": "#FFFFFF",
    "tag_bg":  "#D8F3DC",
    "tag_fg":  "#1B4332",
}

# ── App ────────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Study Summarizer")
        self.geometry("960x680")
        self.minsize(800, 560)
        self.configure(bg=C["bg"])

        self._mode = tk.StringVar(value="summary")
        self._n    = tk.IntVar(value=3)
        self._last = ""
        self._hist: list[dict] = []

        self._build()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build(self):
        # Header
        hdr = tk.Frame(self, bg=C["accent"], padx=24, pady=16)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Study Summarizer",
                 font=("Georgia", 17, "bold"),
                 bg=C["accent"], fg="#fff").pack(anchor="w")
        tk.Label(hdr, text="TF-IDF extractive NLP  ·  no internet required",
                 font=("Georgia", 10, "italic"),
                 bg=C["accent"], fg="#74C69D").pack(anchor="w")

        # Body
        body = tk.Frame(self, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=20, pady=16)

        left = tk.Frame(body, bg=C["bg"])
        left.pack(side="left", fill="both", expand=True)
        tk.Frame(body, bg=C["border"], width=1).pack(side="left", fill="y", padx=14)
        right = tk.Frame(body, bg=C["bg"], width=350)
        right.pack(side="left", fill="both")
        right.pack_propagate(False)

        self._build_left(left)
        self._build_right(right)

        # Status bar
        tk.Frame(self, bg=C["border"], height=1).pack(fill="x")
        self._status = tk.StringVar(value="Ready")
        tk.Label(self, textvariable=self._status,
                 font=("Helvetica Neue", 9),
                 bg=C["surface"], fg=C["muted"],
                 anchor="w", padx=16, pady=5).pack(fill="x")

    def _build_left(self, p):
        FL = ("Helvetica Neue", 9, "bold")

        # Mode
        tk.Label(p, text="MODE", font=FL, bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(0,5))
        row = tk.Frame(p, bg=C["bg"])
        row.pack(fill="x", pady=(0, 10))
        self._mbtns = {}
        for val, lbl in [("summary","📋 Summary"),("bullets","• Key Points"),
                          ("qa","❓ Q & A"),("simple","💡 Simplified")]:
            b = tk.Button(row, text=lbl, font=("Helvetica Neue", 10),
                          relief="flat", cursor="hand2", padx=10, pady=5,
                          bd=1, highlightthickness=1,
                          command=lambda v=val: self._set_mode(v))
            b.pack(side="left", padx=(0, 6))
            self._mbtns[val] = b
        self._set_mode("summary")

        # Slider
        tk.Label(p, text="SENTENCES IN OUTPUT", font=FL,
                 bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(4, 4))
        sc = tk.Frame(p, bg=C["bg"])
        sc.pack(fill="x", pady=(0, 10))
        tk.Scale(sc, from_=1, to=8, orient="horizontal", variable=self._n,
                 font=("Helvetica Neue", 9), bg=C["bg"], fg=C["text"],
                 troughcolor=C["border"], activebackground=C["accent2"],
                 highlightthickness=0, bd=0, length=220, showvalue=True
                 ).pack(side="left")
        tk.Label(sc, text="sentences", font=("Helvetica Neue", 9),
                 bg=C["bg"], fg=C["muted"]).pack(side="left", padx=6)

        # Input
        tk.Label(p, text="PASTE YOUR STUDY MATERIAL", font=FL,
                 bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(4, 4))
        self._inp = scrolledtext.ScrolledText(
            p, height=14, wrap="word", font=("Helvetica Neue", 11),
            relief="flat", bg=C["surface"], fg=C["text"],
            insertbackground=C["accent"], padx=12, pady=10,
            bd=1, highlightthickness=1,
            highlightbackground=C["border"], highlightcolor=C["accent2"]
        )
        self._inp.pack(fill="both", expand=True)
        self._inp.bind("<KeyRelease>", lambda e: self._wc_lbl.config(
            text=f"{word_count(self._inp.get('1.0','end-1c')):,} words"))

        # Bottom bar
        bot = tk.Frame(p, bg=C["bg"])
        bot.pack(fill="x", pady=(8, 0))
        self._wc_lbl = tk.Label(bot, text="0 words",
                                font=("Helvetica Neue", 9),
                                bg=C["bg"], fg=C["muted"])
        self._wc_lbl.pack(side="left")
        self._go = tk.Button(bot, text="Summarize →",
                             font=("Helvetica Neue", 11, "bold"),
                             bg=C["btn"], fg=C["btn_txt"],
                             activebackground=C["accent2"], activeforeground="#fff",
                             relief="flat", cursor="hand2", padx=18, pady=7,
                             command=self._run)
        self._go.pack(side="right", padx=(6, 0))
        tk.Button(bot, text="Clear",
                  font=("Helvetica Neue", 10),
                  bg=C["surface"], fg=C["muted"],
                  relief="flat", cursor="hand2", padx=12, pady=7,
                  bd=1, highlightthickness=1, highlightbackground=C["border"],
                  command=self._clear).pack(side="right")

    def _build_right(self, p):
        FL = ("Helvetica Neue", 9, "bold")

        top = tk.Frame(p, bg=C["bg"])
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text="RESULT", font=FL, bg=C["bg"], fg=C["muted"]).pack(side="left")
        self._tag = tk.Label(top, text="", font=("Helvetica Neue", 8, "bold"),
                             bg=C["tag_bg"], fg=C["tag_fg"], padx=8, pady=3)
        self._tag.pack(side="left", padx=8)

        self._rbox = scrolledtext.ScrolledText(
            p, wrap="word", font=("Georgia", 12),
            relief="flat", bg=C["surface"], fg=C["text"],
            padx=14, pady=12, state="disabled",
            bd=1, highlightthickness=1, highlightbackground=C["border"]
        )
        self._rbox.pack(fill="both", expand=True)

        act = tk.Frame(p, bg=C["bg"])
        act.pack(fill="x", pady=(8, 0))
        for lbl, cmd in [("Copy", self._copy), ("Save .txt", self._save)]:
            tk.Button(act, text=lbl, font=("Helvetica Neue", 10),
                      bg=C["surface"], fg=C["muted"],
                      relief="flat", cursor="hand2", padx=10, pady=6,
                      bd=1, highlightthickness=1, highlightbackground=C["border"],
                      command=cmd).pack(side="left", padx=(0, 6))

        self._rstats = tk.Label(p, text="", font=("Helvetica Neue", 9),
                                fg=C["muted"], bg=C["bg"])
        self._rstats.pack(anchor="w", pady=(6, 0))

        # History
        tk.Frame(p, bg=C["border"], height=1).pack(fill="x", pady=(14, 6))
        tk.Label(p, text="HISTORY", font=FL, bg=C["bg"], fg=C["muted"]).pack(anchor="w", pady=(0,6))
        self._hframe = tk.Frame(p, bg=C["bg"])
        self._hframe.pack(fill="x")

    # ── Behaviour ──────────────────────────────────────────────────────────────

    def _set_mode(self, val):
        self._mode.set(val)
        for v, b in self._mbtns.items():
            b.config(bg=C["accent"] if v == val else C["surface"],
                     fg="#fff"     if v == val else C["muted"],
                     highlightbackground=C["accent"] if v == val else C["border"])

    def _clear(self):
        self._inp.delete("1.0", "end")
        self._show("", "", "")
        self._wc_lbl.config(text="0 words")
        self._status.set("Cleared")

    def _run(self):
        text = self._inp.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("No input", "Paste some study material first.")
            return
        if word_count(text) < 10:
            messagebox.showwarning("Too short", "Please enter at least 10 words.")
            return
        self._go.config(state="disabled", text="Working…")
        self._status.set("Summarizing…")
        threading.Thread(target=self._worker, args=(text,), daemon=True).start()

    def _worker(self, text):
        mode = self._mode.get()
        n    = self._n.get()
        labels = {"summary":"Summary","bullets":"Key Points","qa":"Q & A","simple":"Simplified"}
        try:
            result = run_summary(text, mode, n)
            in_w   = word_count(text)
            out_w  = word_count(result)
            pct    = round((1 - out_w / in_w) * 100) if in_w else 0
            stats  = f"In: {in_w:,} words  ·  Out: {out_w:,} words  ·  {pct}% shorter"
            self.after(0, self._show, result, labels[mode], stats)
            self.after(0, self._push_history,
                       text[:65].replace("\n"," ") + "…", labels[mode], result)
            self.after(0, self._status.set, f"Done — {labels[mode]}")
        except Exception as e:
            self.after(0, messagebox.showerror, "Error", str(e))
            self.after(0, self._status.set, "Error")
        finally:
            self.after(0, self._go.config, {"state":"normal","text":"Summarize →"})

    def _show(self, text, label, stats):
        self._last = text
        self._rbox.config(state="normal")
        self._rbox.delete("1.0", "end")
        if text:
            self._rbox.insert("1.0", text)
        self._rbox.config(state="disabled")
        self._tag.config(text=f"  {label}  " if label else "")
        self._rstats.config(text=stats)

    def _copy(self):
        if self._last:
            self.clipboard_clear()
            self.clipboard_append(self._last)
            self._status.set("Copied to clipboard")

    def _save(self):
        if not self._last:
            messagebox.showinfo("Nothing to save", "Generate a summary first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text file","*.txt"),("All files","*.*")],
            initialfile="summary.txt")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._last)
            self._status.set(f"Saved → {path}")

    def _push_history(self, snippet, label, result):
        self._hist.insert(0, {"s": snippet, "l": label, "r": result})
        if len(self._hist) > 5:
            self._hist.pop()
        for w in self._hframe.winfo_children():
            w.destroy()
        for item in self._hist:
            card = tk.Frame(self._hframe, bg=C["hilight"], padx=8, pady=6, cursor="hand2")
            card.pack(fill="x", pady=(0, 5))
            tk.Label(card, text=item["l"], font=("Helvetica Neue", 8, "bold"),
                     bg=C["hilight"], fg=C["accent"]).pack(anchor="w")
            tk.Label(card, text=item["s"], font=("Helvetica Neue", 9),
                     bg=C["hilight"], fg=C["muted"],
                     wraplength=290, justify="left").pack(anchor="w")
            for w in (card, *card.winfo_children()):
                w.bind("<Button-1>",
                       lambda e, r=item["r"], l=item["l"]: self._show(r, l, ""))

if __name__ == "__main__":
    App().mainloop()