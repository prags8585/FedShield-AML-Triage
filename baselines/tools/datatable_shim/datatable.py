"""Minimal pandas-backed stand-in for the few datatable calls used by Multi-GNN's format_kaggle_files.py (arm64 Macs have no datatable build)."""
import pandas as pd
str32 = "str32"
f = None
def join(*a, **k): raise NotImplementedError
class sort:
    def __init__(self, col): self.col = col
class Frame:
    def __init__(self, df): self.df = df
    @property
    def nrows(self): return len(self.df)
    def __getitem__(self, key):
        if len(key) == 3 and isinstance(key[2], sort):
            return Frame(self.df.sort_values(self.df.columns[key[2].col], kind="stable"))
        i, c = key
        j = c if isinstance(c, int) else self.df.columns.get_loc(c)
        return self.df.iat[i, j]
    def to_csv(self, path): self.df.to_csv(path, index=False)
def fread(path, columns=None):
    return Frame(pd.read_csv(path, dtype=str if columns else None, keep_default_na=False))
