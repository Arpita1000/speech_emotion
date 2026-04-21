import argparse
import os
import re
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def patch_data_path_in_notebook(nb, data_path: str) -> bool:
    """Replace DATA_PATH assignment in code cells. Returns True if replaced."""
    pattern = re.compile(r"^\s*DATA_PATH\s*=\s*r?['\"].*?['\"]\s*$", re.MULTILINE)
    replaced = False
    replacement_line = f'DATA_PATH = r"{data_path}"'

    for cell in nb.cells:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if "DATA_PATH" not in source:
            continue
        # Use a function replacement so Windows backslashes are not treated
        # as regex escape sequences in the replacement template.
        new_source, count = pattern.subn(lambda _m: replacement_line, source, count=1)
        if count > 0:
            cell["source"] = new_source
            replaced = True
            break
    return replaced


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trainspec.ipynb from terminal.")
    parser.add_argument(
        "--notebook",
        default="trainspec.ipynb",
        help="Notebook file to execute (default: trainspec.ipynb)",
    )
    parser.add_argument(
        "--data-path",
        default=str(Path.cwd() / "archive"),
        help="Dataset folder path (default: ./archive)",
    )
    parser.add_argument(
        "--output",
        default="trainspec.executed.ipynb",
        help="Output executed notebook file (default: trainspec.executed.ipynb)",
    )
    args = parser.parse_args()

    notebook_path = Path(args.notebook).resolve()
    if not notebook_path.exists():
        raise FileNotFoundError(f"Notebook not found: {notebook_path}")

    data_path = Path(args.data_path).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found: {data_path}")

    with notebook_path.open("r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    patched = patch_data_path_in_notebook(nb, str(data_path))
    if not patched:
        print("Warning: DATA_PATH assignment not found; notebook will run as-is.")
    else:
        print(f"Using DATA_PATH = {data_path}")

    ep = ExecutePreprocessor(timeout=-1, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(notebook_path.parent)}})

    output_path = Path(args.output).resolve()
    with output_path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print("Training notebook executed successfully.")
    print(f"Executed notebook saved to: {output_path}")
    print("Expected generated files in project root:")
    print("- emotion_model_hybrid.h5 (or .keras)")
    print("- scaler.pkl")
    print("- label_encoder.pkl")


if __name__ == "__main__":
    main()
