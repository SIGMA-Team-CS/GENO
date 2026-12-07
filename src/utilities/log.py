import sys


def log(text, end="\n", file=None, flush: bool = True):
    print(text, end=end, file=file if file is not None else sys.stdout, flush=flush)
