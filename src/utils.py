import os

def ensure_dirs():
    dirs = ["models", "figures"]
    for d in dirs:
        if not os.path.exists(d):
            os.makedirs(d)
