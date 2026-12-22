"""A small Tk file browser that never calls native macOS file dialogs."""
from __future__ import annotations

import os
from pathlib import Path

FITS_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz",
                 ".fz", ".fits.fz", ".fit.fz")


def directory_entries(directory, *, fits_only=True, show_hidden=False):
    """Return sorted (path, is_directory) pairs; directories always navigable."""
    rows = []
    with os.scandir(directory) as entries:
        for entry in entries:
            if not show_hidden and entry.name.startswith("."):
                continue
            try:
                folder = entry.is_dir()
                if not folder and not entry.is_file():
                    continue
            except OSError:
                continue
            if folder or not fits_only or entry.name.lower().endswith(FITS_SUFFIXES):
                rows.append((Path(entry.path), folder))
    return sorted(rows, key=lambda row: (not row[1], row[0].name.casefold()))


def browse_fits(parent, initial=None):
    """Modal Finder-like folder navigation, with no native open-file picker.

    Return a filename or an empty string on cancel. Loading and validation
    are left to the caller; this function never opens the selected file.
    """
    import tkinter as tk
    from tkinter import ttk

    initial = Path(initial).expanduser() if initial else Path.cwd()
    if not initial.is_dir():
        initial = initial.parent
    if not initial.is_dir():
        initial = Path.home()

    win = tk.Toplevel(parent)
    win.title("Choose FITS image")
    win.transient(parent)
    win.geometry("800x480")
    win.minsize(520, 300)
    pathvar = tk.StringVar(win, value=str(initial))
    filtervar = tk.BooleanVar(win, value=True)
    hiddenvar = tk.BooleanVar(win, value=False)
    note = tk.StringVar(win)
    chosen = [""]
    current = [initial]
    rows = {}

    toolbar = ttk.Frame(win, padding=8)
    toolbar.pack(fill="x")
    ttk.Button(toolbar, text="↑ Parent", command=lambda: navigate(current[0].parent)).pack(side="left")
    pathentry = ttk.Entry(toolbar, textvariable=pathvar)
    pathentry.pack(side="left", fill="x", expand=True, padx=6)
    ttk.Button(toolbar, text="Go", command=lambda: navigate(pathvar.get())).pack(side="left")
    pathentry.bind("<Return>", lambda _e: navigate(pathvar.get()))

    body = ttk.Frame(win, padding=(8, 0))
    body.pack(fill="both", expand=True)
    shortcuts = ttk.Frame(body, padding=(0, 0, 8, 0))
    shortcuts.pack(side="left", fill="y")
    home = Path.home()
    places = [("Current folder", Path.cwd()), ("Home", home),
              ("Desktop", home / "Desktop"), ("Documents", home / "Documents"),
              ("Downloads", home / "Downloads"), ("Volumes", Path("/Volumes")),
              ("Root", Path(home.anchor))]
    ttk.Label(shortcuts, text="Places").pack(anchor="w", pady=(0, 6))
    for label, path in places:
        if path.is_dir():
            ttk.Button(shortcuts, text=label, command=lambda p=path: navigate(p)).pack(fill="x", pady=2)
    ttk.Separator(body, orient="vertical").pack(side="left", fill="y", padx=(0, 8))
    listing = ttk.Frame(body)
    listing.pack(fill="both", expand=True)
    tree = ttk.Treeview(listing, columns=("kind",), show="tree headings", selectmode="browse")
    tree.heading("#0", text="Name", anchor="w")
    tree.heading("kind", text="Kind", anchor="w")
    tree.column("#0", width=420, minwidth=160)
    tree.column("kind", width=100, minwidth=65, stretch=False)
    scroll = ttk.Scrollbar(listing, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)

    options = ttk.Frame(win, padding=(8, 5))
    options.pack(fill="x")
    ttk.Checkbutton(options, text="FITS files only", variable=filtervar,
                    command=lambda: navigate(current[0])).pack(side="left")
    ttk.Checkbutton(options, text="Show hidden", variable=hiddenvar,
                    command=lambda: navigate(current[0])).pack(side="left", padx=8)
    ttk.Label(options, textvariable=note, wraplength=510).pack(side="left", fill="x", expand=True)
    footer = ttk.Frame(win, padding=8)
    footer.pack(fill="x")
    ttk.Button(footer, text="Cancel", command=win.destroy).pack(side="right")
    open_button = ttk.Button(footer, text="Open", command=lambda: activate(), state="disabled")
    open_button.pack(side="right", padx=6)

    def navigate(path):
        try:
            directory = Path(path).expanduser()
            contents = directory_entries(directory, fits_only=filtervar.get(), show_hidden=hiddenvar.get())
        except (OSError, ValueError) as exc:
            note.set(str(exc))
            pathvar.set(str(current[0]))
            return
        current[0] = directory.absolute()
        pathvar.set(str(current[0]))
        tree.delete(*tree.get_children())
        rows.clear()
        for i, (path, folder) in enumerate(contents):
            iid = str(i)
            rows[iid] = (path, folder)
            tree.insert("", "end", iid=iid, text=path.name,
                        values=("Folder" if folder else "FITS" if path.name.lower().endswith(FITS_SUFFIXES) else "File",))
        note.set(f"{len(contents)} items")
        open_button.configure(state="disabled")

    def selected(_event=None):
        selection = tree.selection()
        item = rows.get(selection[0]) if selection else None
        open_button.configure(state="normal" if item else "disabled",
                              text="Open folder" if item and item[1] else "Open")
        return item

    def activate(_event=None):
        item = selected()
        if not item:
            return
        path, folder = item
        if folder:
            navigate(path)
        elif path.is_file():
            chosen[0] = str(path.absolute())
            win.destroy()
        else:
            note.set("This file is no longer available.")

    tree.bind("<<TreeviewSelect>>", selected)
    tree.bind("<Double-1>", activate)
    tree.bind("<Return>", activate)
    win.bind("<Escape>", lambda _e: win.destroy())
    win.protocol("WM_DELETE_WINDOW", win.destroy)
    navigate(initial)
    win.wait_visibility()
    win.grab_set()
    pathentry.focus_set()
    parent.wait_window(win)
    return chosen[0]
