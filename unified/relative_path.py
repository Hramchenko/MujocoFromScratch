import os

def relative_path(base, path):
    dir_name = os.path.dirname(base)
    r = os.path.join(dir_name, path)
    return r