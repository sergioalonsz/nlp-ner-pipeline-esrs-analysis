"""CLI / UI helper utilities: file selectors, path validation, console output."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog
    HAVE_TK: bool = True
except ImportError:
    HAVE_TK = False

try:
    from rich.console import Console
    from rich.panel import Panel  # noqa: F401
    from rich.table import Table  # noqa: F401
    from rich.text import Text  # noqa: F401
    from rich import box  # noqa: F401
    console: Console | None = Console()
    HAVE_RICH: bool = True
except ImportError:
    console = None
    HAVE_RICH = False

try:
    from langdetect import detect, LangDetectException  # noqa: F401
    HAVE_LANG: bool = True
except ImportError:
    HAVE_LANG = False


def clear_screen() -> None:
    """Clear the terminal screen (cross-platform)."""
    os.system("cls" if os.name == "nt" else "clear")


def open_selector(
    mode: str = "folder",
    file_ext: list[tuple[str, str]] | None = None,
) -> Path | list[Path] | None:
    """Open a native folder / file selection dialog.

    On macOS uses AppleScript for a more reliable experience; falls back
    to tkinter on other platforms.

    Args:
        mode: ``"folder"`` for directory selection, ``"files"`` for one
            or more file selection.
        file_ext: Optional list of ``(label, pattern)`` tuples used to
            filter file types (e.g. ``[("PDF files", "*.pdf")]``).

    Returns:
        A single ``Path`` for folder mode, a ``list[Path]`` for files
        mode, or ``None`` if the user cancelled.
    """
    if sys.platform == "darwin":
        try:
            if mode == "folder":
                script = 'POSIX path of (choose folder with prompt "Selecciona una carpeta")'
                result = subprocess.run(
                    ["osascript", "-e", script],
                    capture_output=True, text=True, check=False,
                )
                if result.returncode != 0:
                    return None
                output = result.stdout.strip()
                return Path(output) if output else None

            if mode == "files":
                script = (
                    'set selectedFiles to choose file with prompt "Selecciona archivo(s)" '
                    'with multiple selections allowed\n'
                    'set outList to {}\n'
                    'repeat with f in selectedFiles\n'
                    'set end of outList to POSIX path of f\n'
                    'end repeat\n'
                    'return outList as string'
                )
                result = subprocess.run(
                    ["osascript", "-e", script],
                    capture_output=True, text=True, check=False,
                )
                if result.returncode != 0:
                    return None
                output = result.stdout.strip()
                if not output:
                    return None
                selected_paths = [Path(p.strip()) for p in output.split(",") if p.strip()]
                if file_ext:
                    allowed_ext: set[str] = set()
                    for _, pattern in file_ext:
                        if pattern.startswith("*."):
                            allowed_ext.add(pattern[1:].lower())
                    if allowed_ext:
                        selected_paths = [p for p in selected_paths if p.suffix.lower() in allowed_ext]
                return selected_paths if selected_paths else None
        except Exception as e:
            print(f"❌ Error abriendo selector nativo de macOS: {e}")
            return None

    if not HAVE_TK:
        print("❌ Error: tkinter no está disponible.")
        return None

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        if mode == "folder":
            selection = filedialog.askdirectory(title="Selecciona una carpeta")
            return Path(selection) if selection else None
        if mode == "files":
            selection = filedialog.askopenfilenames(
                title=f"Selecciona archivo(s) {file_ext[0][1] if file_ext else ''}",
                filetypes=file_ext,
            )
            return [Path(f) for f in selection] if selection else None
        return None
    except Exception as e:
        print(f"❌ Error abriendo selector: {e}")
        return None
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def get_files_for_processing(
    prompt_text: str,
    default_path: str,
    required_ext: str,
) -> list[Path]:
    """Collect files matching *required_ext* via interactive input modes.

    Offers the user four options: use the default path, open a folder
    picker, open a file picker, or type a path manually.  Loops until at
    least one valid file is selected.

    Args:
        prompt_text: Instructional message displayed to the user.
        default_path: Fallback directory used when the user presses Enter.
        required_ext: File extension filter including the dot
            (e.g. ``".pdf"``).

    Returns:
        Non-empty list of ``Path`` objects matching the extension.
    """
    required_ext = required_ext.lower()
    while True:
        print("-" * 60)
        if HAVE_RICH:
            console.print(f"[bold cyan]{prompt_text} (Formato requerido: {required_ext})[/]")
            console.print("[dim]Opciones:[/]")
            console.print(f"[dim]  [ENTER]  Usar ruta por defecto: '{default_path}'[/]")
            console.print("[dim]  [green]'C'[/]      Seleccionar CARPETA (Ventana)[/]")
            console.print("[dim]  [yellow]'A'[/]      Seleccionar ARCHIVO(S) (Ventana)[/]")
            console.print("[dim]  [white]...[/]      Escribir ruta manual[/]")
            user_input = console.input("[bold yellow]Tu elección: [/]")
        else:
            print(f"{prompt_text} ({required_ext})\n[ENTER] Default | [C]arpeta | [A]rchivos | Ruta manual")
            user_input = input("Tu elección: ")

        user_input = user_input.strip().strip('"').strip("'").strip()
        final_files_list: list[Path] = []

        if not user_input:
            target_path = Path(default_path)
            if target_path.is_dir():
                final_files_list = list(target_path.glob(f"*{required_ext}"))
            elif target_path.is_file() and target_path.suffix.lower() == required_ext:
                final_files_list = [target_path]
            else:
                print(f"⚠️ La ruta por defecto no contiene archivos {required_ext} válidos.")
                continue
        elif user_input.lower() == "c":
            selected_dir = open_selector(mode="folder")
            if selected_dir:
                final_files_list = list(selected_dir.glob(f"*{required_ext}"))
                print(f"📂 Carpeta seleccionada. Encontrados {len(final_files_list)} archivos {required_ext}.")
            else:
                continue
        elif user_input.lower() == "a":
            tk_filter = [(f"Archivos {required_ext.upper()}", f"*{required_ext}")]
            selected_files = open_selector(mode="files", file_ext=tk_filter)
            if selected_files:
                final_files_list = [f for f in selected_files if f.suffix.lower() == required_ext]
                print(f"📄 Archivos seleccionados: {len(final_files_list)}")
            else:
                continue
        else:
            path_obj = Path(user_input)
            if path_obj.is_dir():
                final_files_list = list(path_obj.glob(f"*{required_ext}"))
            elif path_obj.is_file():
                if path_obj.suffix.lower() == required_ext:
                    final_files_list = [path_obj]
                else:
                    print(f"❌ El archivo no es {required_ext}")
                    continue
            else:
                print("❌ Ruta no válida.")
                continue

        if not final_files_list:
            print(f"❌ No se encontraron archivos {required_ext} en la selección. Inténtalo de nuevo.")
            continue
        return final_files_list


def get_valid_output_directory(prompt_text: str, default_path: str) -> Path:
    """Ask the user for an output directory, creating it if needed.

    Args:
        prompt_text: Instructional message displayed to the user.
        default_path: Fallback directory used when the user presses Enter.

    Returns:
        Validated ``Path`` to an existing (or newly created) directory.
    """
    while True:
        if HAVE_RICH:
            console.print(f"[bold cyan]{prompt_text}[/]")
            console.print(f"[dim][ENTER] Default: {default_path} | [green]'V'[/] Ventana | Ruta manual[/]")
            user_input = console.input("[bold yellow]Tu elección: [/]")
        else:
            user_input = input(f"{prompt_text}\n[ENTER] Default ({default_path}) | [V]entana | Ruta: ")

        user_input = user_input.strip().strip('"').strip("'").strip()

        if user_input.lower() == "v":
            path_obj = open_selector(mode="folder")
            if not path_obj:
                continue
        elif not user_input:
            path_obj = Path(default_path)
        else:
            path_obj = Path(user_input)

        try:
            path_obj.mkdir(parents=True, exist_ok=True)
            return path_obj
        except Exception as e:
            print(f"❌ Error con el directorio: {e}")
            continue
