"""Load python files from a repository, skipping irrelevant paths."""
import os

IGNORED_DIRS = {"node_modules", ".git", "dist", "build", "__pycache__", "venv", ".venv"}


def load_python_files(root_dir):
    """Walk root_dir and return paths to every .py file, skipping ignored dirs."""
    py_files = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                py_files.append(os.path.join(dirpath, fname))
    return py_files
