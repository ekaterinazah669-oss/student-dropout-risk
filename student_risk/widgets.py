"""Повторно используемые виджеты просмотра текста и данных."""

import tkinter as tk
from tkinter import ttk


class TextPanel(ttk.Frame):
    def __init__(self, parent, height=10):
        super().__init__(parent)
        self.text = tk.Text(
            self, wrap="word", height=height, font=("Consolas", 10), state="disabled"
        )
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def set(self, value: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", value)
        self.text.configure(state="disabled")

    def append(self, value: str) -> None:
        self.text.configure(state="normal")
        self.text.insert("end", value + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")


class DataPreview(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.tree = ttk.Treeview(self, show="headings", height=12)
        vertical = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def set(self, frame, dictionary: dict) -> None:
        self.tree.delete(*self.tree.get_children())
        columns = ["row_number"] + list(frame.columns)
        self.tree.configure(columns=columns)
        for column in columns:
            self.tree.heading(
                column, text="Строка" if column == "row_number" else dictionary.get(column, column)
            )
            self.tree.column(
                column, width=100 if column == "row_number" else 210, minwidth=70, stretch=False
            )
        for number, values in enumerate(
            frame.head(100).itertuples(index=False, name=None), start=1
        ):
            self.tree.insert("", "end", iid=str(number), values=(number, *values))

    def clear(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.tree.configure(columns=[])
