"""TOOL: smart_file_navigator

Smart bilingual (Arabic & English) fuzzy file & folder search across the user's
Linux machine.

How it works:
  1. Accepts a primary `query`, an optional list of `similar_names` prepared by
     the AI (e.g. `["geno", "gino", "جينو"]`), and an optional `search_path`
     when the user names a specific directory.
  2. When `search_path` is omitted, searches the user's popular folders first
     (`Desktop`, `Documents`, `Downloads`, `Pictures`, `Videos`, `Music`, `$HOME`
     top-level, plus mounted drives under `/run/media/$USER`) while skipping heavy
     noise folders (`.git`, `node_modules`, `venv`, `__pycache__`, `.cache`, Trash).
  3. Ranks candidates using normalized Arabic/English exact, prefix, substring,
     token-overlap, and fuzzy (`SequenceMatcher`) similarity scores.
  4. If nothing matches, returns a clear not-found message so the AI can ask the
     user which folder or alternative file name to search next.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

# Heavy / noisy directories skipped during recursive search so queries stay fast (<2s)
_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".cache",
    ".npm",
    ".cargo",
    ".rustup",
    "site-packages",
    "Trash",
    ".Trash-1000",
    "lost+found",
    ".steam",
    "snap",
}

# Friendly Arabic & English folder aliases mapped to real paths under `$HOME`
_FOLDER_ALIASES = {
    "desktop": "Desktop",
    "سطح المكتب": "Desktop",
    "الديسكتوب": "Desktop",
    "ديسكتوب": "Desktop",
    "documents": "Documents",
    "docs": "Documents",
    "المستندات": "Documents",
    "مستندات": "Documents",
    "downloads": "Downloads",
    "التحميلات": "Downloads",
    "التنزيلات": "Downloads",
    "داونلودز": "Downloads",
    "pictures": "Pictures",
    "photos": "Pictures",
    "الصور": "Pictures",
    "صور": "Pictures",
    "videos": "Videos",
    "الفيديوهات": "Videos",
    "فيديوهات": "Videos",
    "music": "Music",
    "الموسيقى": "Music",
    "home": "",
    "الهوم": "",
    "هوم": "",
}

_ARABIC_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_SEP_RE = re.compile(r"[\s_\-.]+")


# Normalize Arabic & English filenames/queries for resilient fuzzy matching.
def _normalize_name(text: str) -> str:
    raw = (text or "").strip().lower()
    raw = _ARABIC_TASHKEEL_RE.sub("", raw)
    raw = raw.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    raw = raw.replace("ة", "ه").replace("ى", "ي")
    raw = _SEP_RE.sub(" ", raw)
    return raw.strip()


# Parse `similar_names` or `file_types` whether passed as a list, JSON array, or comma-separated string.
def _coerce_str_list(value: Optional[Sequence[str] | str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(raw)
                    if isinstance(parsed, list):
                        return [str(x).strip() for x in parsed if str(x).strip()]
                except Exception:
                    pass
        return [part.strip() for part in re.split(r"[,،;\n]+", raw) if part.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


# Resolve a user-provided folder path or Arabic/English alias (e.g. "Downloads", "سطح المكتب").
def _resolve_search_roots(search_path: Optional[str]) -> List[Tuple[Path, int]]:
    home = Path.home()
    raw = (search_path or "").strip()
    if raw:
        alias_rel = _FOLDER_ALIASES.get(raw.lower())
        if alias_rel is not None:
            resolved = (home / alias_rel) if alias_rel else home
            return [(resolved, 5)] if resolved.is_dir() else []
        expanded = Path(os.path.expandvars(raw)).expanduser()
        if not expanded.is_absolute():
            candidate = home / expanded
            if candidate.is_dir():
                return [(candidate, 5)]
        return [(expanded, 5)] if expanded.is_dir() else []

    roots: List[Tuple[Path, int]] = []
    # 1. Popular user directories (deep search)
    for sub in ("Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music", "Projects", "Programming"):
        p = home / sub
        if p.is_dir():
            roots.append((p, 4))

    # 2. Top-level items directly inside `$HOME` (shallow depth 2)
    roots.append((home, 2))

    # 3. Mounted user drives under `/run/media/<user>` or `/media/<user>` (depth 4)
    user = os.environ.get("USER") or home.name
    for media_base in (Path("/run/media") / user, Path("/media") / user):
        if media_base.is_dir():
            try:
                for mount in media_base.iterdir():
                    if mount.is_dir():
                        roots.append((mount, 4))
            except OSError:
                pass

    return roots


# Compute a 0.0..1.0 fuzzy match score for a candidate file/folder name against all query variants.
def _score_candidate(name: str, norm_queries: List[str]) -> float:
    stem = Path(name).stem
    norm_full = _normalize_name(name)
    norm_stem = _normalize_name(stem)
    if not norm_stem and not norm_full:
        return 0.0

    best = 0.0
    stem_tokens = set(norm_stem.split())
    for q in norm_queries:
        if not q:
            continue
        if q == norm_stem or q == norm_full:
            return 1.0
        if norm_stem.startswith(q) or norm_full.startswith(q):
            best = max(best, 0.94)
            continue
        if len(q) >= 3 and (q in norm_stem or q in norm_full):
            best = max(best, 0.88)
            continue

        q_tokens = set(q.split())
        if q_tokens and stem_tokens:
            overlap = len(q_tokens & stem_tokens) / len(q_tokens)
            if overlap >= 0.5:
                best = max(best, 0.72 + 0.14 * overlap)

        ratio = difflib.SequenceMatcher(None, q, norm_stem).ratio()
        if ratio >= 0.62:
            best = max(best, ratio * 0.90)

        # Also compare against individual words in multi-word filenames
        for tok in stem_tokens:
            if len(tok) >= 3:
                tok_ratio = difflib.SequenceMatcher(None, q, tok).ratio()
                if tok_ratio >= 0.72:
                    best = max(best, tok_ratio * 0.86)

    return best


# Format byte sizes cleanly (e.g. `14.2 KB`, `3.8 MB`).
def _format_size(num_bytes: int) -> str:
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} GB"


# Walk a root directory up to `max_depth`, pruning noisy folders and honoring a deadline.
def _walk_limited(root: Path, max_depth: int, deadline: float) -> Iterable[Tuple[Path, bool]]:
    root_str = str(root)
    base_depth = root_str.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(root_str, topdown=True, followlinks=False):
        if time.monotonic() > deadline:
            break
        cur_depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        # Prune hidden and noisy system/build directories in-place
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and not d.startswith(".")
        ]
        for d in dirnames:
            yield Path(dirpath) / d, True
        for fn in filenames:
            if fn.startswith("."):
                continue
            yield Path(dirpath) / fn, False
        if cur_depth >= max_depth:
            dirnames[:] = []


# Public GENO tool entrypoint for smart fuzzy file & folder discovery.
def smart_file_navigator(
    query: str = "",
    similar_names: Optional[List[str] | str] = None,
    search_path: str = "",
    file_types: Optional[List[str] | str] = None,
    include_folders: bool = True,
    max_results: int = 12,
    max_depth: int = 5,
) -> str:
    """Intelligently search user files & folders using fuzzy matching and AI-supplied name variants.

    Parameters:
        query           (str)        : Primary name or keyword the user remembers (e.g. `"geno"`).
        similar_names   (list | str) : Optional list of similar/alternative spellings or translations
                                       prepared by the AI (e.g. `["geno", "gino", "جينو"]`).
        search_path     (str)        : Optional specific directory path or alias (e.g. `"~/Documents"`,
                                       `"Desktop"`, `"سطح المكتب"`). If empty, searches popular user
                                       folders (`Desktop`, `Documents`, `Downloads`, `Pictures`,
                                       `Videos`, `Music`, `$HOME`, and mounted drives).
        file_types      (list | str) : Optional extensions filter (e.g. `[".pdf", ".docx"]`).
        include_folders (bool)       : Include matching folders in results (default: True).
        max_results     (int)        : Maximum number of ranked results to return (default: 12).
        max_depth       (int)        : Maximum recursion depth when `search_path` is provided (default: 5).

    Returns:
        str : Ranked matching file/folder paths with sizes and dates, or a clear not-found
              message prompting the AI to ask the user for a specific folder or file name.
    """
    raw_queries: List[str] = []
    if (query or "").strip():
        raw_queries.append(query.strip())
    raw_queries.extend(_coerce_str_list(similar_names))

    norm_queries = list(dict.fromkeys(_normalize_name(q) for q in raw_queries if _normalize_name(q)))
    if not norm_queries:
        return "Error: Provide 'query' or 'similar_names' to search for files."

    ext_filters = {
        (e.lower() if e.startswith(".") else f".{e.lower()}")
        for e in _coerce_str_list(file_types)
    }
    roots = _resolve_search_roots(search_path)
    if not roots:
        return (
            f"Error: Search folder '{search_path}' does not exist. "
            "Ask the user to confirm the exact folder path."
        )

    limit = max(1, min(int(max_results or 12), 40))
    depth_cap = max(1, min(int(max_depth or 5), 8))
    deadline = time.monotonic() + 4.5

    seen_paths: set[str] = set()
    matches: List[Tuple[float, float, Path, bool]] = []

    for root, default_depth in roots:
        eff_depth = depth_cap if (search_path or "").strip() else min(default_depth, depth_cap)
        for path, is_dir in _walk_limited(root, eff_depth, deadline):
            if is_dir and not include_folders:
                continue
            if not is_dir and ext_filters and path.suffix.lower() not in ext_filters:
                continue

            key = str(path)
            if key in seen_paths:
                continue
            seen_paths.add(key)

            score = _score_candidate(path.name, norm_queries)
            if score < 0.62:
                continue

            try:
                mtime = path.stat().st_mtime
            except OSError:
                mtime = 0.0
            matches.append((score, mtime, path, is_dir))

        if time.monotonic() > deadline:
            break

    if not matches:
        searched_desc = (
            f"'{search_path}'"
            if (search_path or "").strip()
            else ", ".join(r.name or str(r) for r, _ in roots[:7])
        )
        return (
            f"No matching files or folders found for {raw_queries} in {searched_desc}. "
            "Ask the user which specific folder path or alternative name they would like to search."
        )

    # Sort by highest fuzzy score first, then most recently modified
    matches.sort(key=lambda item: (round(item[0], 3), item[1]), reverse=True)
    top = matches[:limit]

    lines = [f"Found {len(matches)} match(es) for {', '.join(raw_queries[:4])} (showing top {len(top)}):"]
    for idx, (score, mtime, path, is_dir) in enumerate(top, start=1):
        kind = "DIR " if is_dir else "FILE"
        size_s = ""
        if not is_dir:
            try:
                size_s = f" | {_format_size(path.stat().st_size)}"
            except OSError:
                size_s = ""
        dt_s = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M") if mtime > 0 else ""
        lines.append(f"{idx}. [{kind}] {path} (match {int(score * 100)}%{size_s}{', ' + dt_s if dt_s else ''})")

    return "\n".join(lines)


# Protected system/root paths that `file_manager(action='delete')` must NEVER remove.
_PROTECTED_DELETE_PATHS = {
    Path("/"),
    Path("/home"),
    Path("/root"),
    Path("/etc"),
    Path("/usr"),
    Path("/opt"),
    Path("/var"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/boot"),
    Path("/sys"),
    Path("/proc"),
    Path("/dev"),
}


# Resolve a user file/folder path supporting `~`, `$HOME`, and Arabic/English folder aliases (e.g. `Desktop/notes.txt`, `سطح المكتب/ملف.txt`).
def _resolve_user_path(raw_path: str) -> Optional[Path]:
    raw = (raw_path or "").strip()
    if not raw:
        return None
    home = Path.home()

    # Exact alias match (e.g. "Desktop", "سطح المكتب", "Downloads")
    low = raw.lower()
    if low in _FOLDER_ALIASES:
        rel = _FOLDER_ALIASES[low]
        return (home / rel) if rel else home

    # Alias prefix match (e.g. "Desktop/project/notes.txt" or "سطح المكتب/تقرير.txt")
    norm_slash = raw.replace("\\", "/")
    head, sep, tail = norm_slash.partition("/")
    if sep and head.strip().lower() in _FOLDER_ALIASES:
        rel = _FOLDER_ALIASES[head.strip().lower()]
        base = (home / rel) if rel else home
        return base / tail.lstrip("/")

    # Normalize common LLM placeholder home paths (`/home/user/...`, `/home/username/...`) when they don't exist
    for placeholder in ("/home/user/", "/home/username/", "/home/your_username/"):
        if norm_slash.lower().startswith(placeholder) and not Path(placeholder.rstrip("/")).exists():
            return home / norm_slash[len(placeholder):].lstrip("/")
    if norm_slash.lower() in ("/home/user", "/home/username") and not Path(norm_slash).exists():
        return home

    expanded = Path(os.path.expandvars(raw)).expanduser()
    if not expanded.is_absolute():
        return home / expanded
    return expanded


def _is_protected_delete_target(target: Path) -> bool:
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    home = Path.home().resolve()
    if resolved == home or resolved in _PROTECTED_DELETE_PATHS:
        return True
    # Protect top-level standard XDG user folders themselves from accidental deletion
    if resolved.parent == home and resolved.name in (
        "Desktop", "Documents", "Downloads", "Pictures", "Videos", "Music", ".config", ".local", ".ssh"
    ):
        return True
    return False


def _move_to_trash(target: Path) -> Tuple[bool, str]:
    """Move a file or folder to the Linux Desktop Trash (never permanently deletes).

    1. Uses `gio trash` on GNOME/Ubuntu (handles `$HOME` and external mounts cleanly).
    2. Falls back to Freedesktop.org Trash spec (`$XDG_DATA_HOME/Trash/{files,info}`
       with valid `.trashinfo` metadata so File Manager Restore works everywhere).
    """
    import subprocess
    import urllib.parse

    resolved = target.resolve()
    xdg_data_override = (os.environ.get("XDG_DATA_HOME") or "").strip()

    # Prefer `gio trash` on normal desktop sessions unless XDG_DATA_HOME is overridden (e.g. isolated tests)
    if not xdg_data_override and shutil.which("gio"):
        try:
            proc = subprocess.run(
                ["gio", "trash", "--", str(target)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0 and not target.exists():
                return True, "gio trash"
        except Exception:
            pass

    # Freedesktop Trash specification fallback (~/.local/share/Trash)
    trash_root = Path(xdg_data_override or (Path.home() / ".local" / "share")) / "Trash"
    files_dir = trash_root / "files"
    info_dir = trash_root / "info"
    try:
        files_dir.mkdir(parents=True, exist_ok=True)
        info_dir.mkdir(parents=True, exist_ok=True)

        base_name = target.name
        candidate = base_name
        counter = 1
        while (files_dir / candidate).exists() or (info_dir / f"{candidate}.trashinfo").exists():
            stem = target.stem if target.is_file() else base_name
            suffix = target.suffix if target.is_file() else ""
            candidate = f"{stem}_{counter}{suffix}"
            counter += 1

        dst_file = files_dir / candidate
        info_file = info_dir / f"{candidate}.trashinfo"
        del_date = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        encoded_path = urllib.parse.quote(str(resolved), safe="/")
        info_content = f"[Trash Info]\nPath={encoded_path}\nDeletionDate={del_date}\n"

        info_file.write_text(info_content, encoding="utf-8")
        try:
            shutil.move(str(target), str(dst_file))
        except Exception:
            info_file.unlink(missing_ok=True)
            raise
        return True, str(dst_file)
    except OSError as exc:
        return False, str(exc)


# Public GENO tool entrypoint for full local File & Folder Management (search, list, create, read, write, move, copy, delete).
def file_manager(
    action: str = "search",
    path: str = "",
    destination: str = "",
    content: str = "",
    query: str = "",
    similar_names: Optional[List[str] | str] = None,
    search_path: str = "",
    file_types: Optional[List[str] | str] = None,
    include_folders: bool = True,
    max_results: int = 12,
    max_depth: int = 5,
    overwrite: bool = True,
) -> str:
    """Full local File & Folder Manager (no terminal needed for everyday file tasks).

    Parameters:
        action          (str)        : One of:
                                       - `'search'` (default): smart fuzzy search across popular folders or `search_path`
                                       - `'list'`: list files & folders inside `path` (or `search_path`)
                                       - `'create_folder'` / `'mkdir'`: create a new folder (with parent dirs)
                                       - `'create_file'` / `'write_file'`: create/write text file with `content`
                                       - `'append_file'`: append `content` to a text file
                                       - `'read_file'`: read a text file's contents
                                       - `'move'` / `'rename'`: move or rename `path` to `destination`
                                       - `'copy'`: copy file or folder from `path` to `destination`
                                       - `'delete'`: safely delete a file or folder at `path`
                                       - `'info'`: inspect metadata (type, size, modified date) of `path`
        path            (str)        : Target file/folder path or alias (e.g. `'~/H/news1.txt'`, `'Desktop/notes.txt'`, `'سطح المكتب/ملف'`).
        destination     (str)        : Destination path for `'move'`/`'rename'`/`'copy'`.
        content         (str)        : Text content for `'create_file'`/`'write_file'`/`'append_file'`.
        query           (str)        : Primary search keyword (for `'search'`).
        similar_names   (list | str) : Alternative spellings/Arabic+English variants (for `'search'`).
        search_path     (str)        : Optional base directory or alias (for `'search'` or `'list'`).
        file_types      (list | str) : Optional extension filter for `'search'` (e.g. `['.pdf', '.txt']`).
        include_folders (bool)       : Include folders in `'search'` results (default: True).
        max_results     (int)        : Max results for `'search'`/`'list'` (default: 12).
        max_depth       (int)        : Max recursion depth for `'search'` (default: 5).
        overwrite       (bool)       : Whether `'create_file'`/`'write_file'` may overwrite an existing file (default: True).
    """
    act = (action or "search").strip().lower().replace("-", "_").replace(" ", "_")

    # Smart auto-dispatch if caller passed `query` without specifying action
    if act in ("search", "find", "locate"):
        return smart_file_navigator(
            query=query or path,
            similar_names=similar_names,
            search_path=search_path or (path if query else ""),
            file_types=file_types,
            include_folders=include_folders,
            max_results=max_results,
            max_depth=max_depth,
        )

    if act in ("list", "ls", "dir", "list_dir"):
        target = _resolve_user_path(path or search_path or "home")
        if target is None or not target.is_dir():
            return f"Error: Directory '{path or search_path}' does not exist."
        limit = max(1, min(int(max_results or 30), 100))
        try:
            entries = sorted(
                (p for p in target.iterdir() if not p.name.startswith(".")),
                key=lambda p: (not p.is_dir(), p.name.lower()),
            )
        except OSError as exc:
            return f"Error: Could not list '{target}': {exc}"
        if not entries:
            return f"Directory '{target}' is empty."
        shown = entries[:limit]
        lines = [f"Contents of {target} ({len(entries)} items, showing {len(shown)}):"]
        for i, p in enumerate(shown, start=1):
            kind = "DIR " if p.is_dir() else "FILE"
            size_s = ""
            if p.is_file():
                try:
                    size_s = f" ({_format_size(p.stat().st_size)})"
                except OSError:
                    pass
            lines.append(f"{i}. [{kind}] {p.name}{size_s}")
        return "\n".join(lines)

    if act in ("create_folder", "mkdir", "make_dir", "new_folder", "create_dir"):
        target = _resolve_user_path(path or search_path)
        if target is None:
            return "Error: 'path' is required for 'create_folder' (e.g. 'Desktop/Projects' or '~/H')."
        try:
            existed = target.is_dir()
            target.mkdir(parents=True, exist_ok=True)
            if existed:
                return f"Folder already exists: {target}"
            return f"Created folder: {target}"
        except OSError as exc:
            return f"Error: Could not create folder '{target}': {exc}"

    if act in ("create_file", "write_file", "write", "new_file", "save_file"):
        target = _resolve_user_path(path)
        if target is None:
            return "Error: 'path' is required for 'create_file' (e.g. 'Desktop/notes.txt' or '~/H/news1.txt')."
        if target.is_dir():
            return f"Error: '{target}' is a directory, not a file."
        if target.exists() and not overwrite:
            return f"Error: File already exists at '{target}' (set overwrite=True to replace)."
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            text_out = "" if content is None else str(content)
            target.write_text(text_out, encoding="utf-8")
            return f"Saved file ({_format_size(len(text_out.encode('utf-8')))}): {target}"
        except OSError as exc:
            return f"Error: Could not write file '{target}': {exc}"

    if act in ("append_file", "append"):
        target = _resolve_user_path(path)
        if target is None:
            return "Error: 'path' is required for 'append_file'."
        if target.is_dir():
            return f"Error: '{target}' is a directory, not a file."
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            text_add = "" if content is None else str(content)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(text_add)
            return f"Appended {len(text_add)} characters to: {target}"
        except OSError as exc:
            return f"Error: Could not append to '{target}': {exc}"

    if act in ("read_file", "read", "cat", "open_file"):
        target = _resolve_user_path(path)
        if target is None or not target.is_file():
            return f"Error: File '{path}' does not exist."
        try:
            data = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error: Could not read file '{target}': {exc}"
        max_chars = 12000
        if len(data) > max_chars:
            return f"File: {target} (showing first {max_chars} of {len(data)} chars)\n{data[:max_chars]}\n... [truncated]"
        return f"File: {target} ({len(data)} chars)\n{data}"

    if act in ("move", "rename", "mv"):
        src = _resolve_user_path(path)
        dst = _resolve_user_path(destination)
        if src is None or not src.exists():
            return f"Error: Source path '{path}' does not exist."
        if dst is None:
            return "Error: 'destination' is required for 'move'/'rename'."
        try:
            if dst.is_dir():
                dst = dst / src.name
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return f"Moved '{src}' -> '{dst}'"
        except OSError as exc:
            return f"Error: Could not move '{src}' to '{dst}': {exc}"

    if act in ("copy", "cp"):
        src = _resolve_user_path(path)
        dst = _resolve_user_path(destination)
        if src is None or not src.exists():
            return f"Error: Source path '{path}' does not exist."
        if dst is None:
            return "Error: 'destination' is required for 'copy'."
        try:
            if src.is_dir():
                if dst.is_dir():
                    dst = dst / src.name
                shutil.copytree(src, dst, dirs_exist_ok=bool(overwrite))
            else:
                if dst.is_dir():
                    dst = dst / src.name
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            return f"Copied '{src}' -> '{dst}'"
        except OSError as exc:
            return f"Error: Could not copy '{src}' to '{dst}': {exc}"

    if act in ("delete", "remove", "rm", "del", "trash"):
        target = _resolve_user_path(path)
        if target is None or not target.exists():
            return f"Error: Path '{path}' does not exist."
        if _is_protected_delete_target(target):
            return f"Error: Refusing to delete protected directory '{target}'."
        kind = "folder" if (target.is_dir() and not target.is_symlink()) else "file"
        ok, detail = _move_to_trash(target)
        if ok:
            return f"Moved {kind} to Trash: {target}"
        return f"Error: Could not move '{target}' to Trash: {detail}"


    if act in ("open", "launch", "xdg_open"):
        target = _resolve_user_path(path or query)
        if target is None or not target.exists():
            return f"Error: Path '{path or query}' does not exist."
        explicit_app = (destination or "").strip()
        opener = shutil.which(explicit_app) if explicit_app else None
        if not opener:
            opener = shutil.which("xdg-open")
        if not opener:
            return "Error: 'xdg-open' is not installed on this system."
        try:
            subprocess.Popen(
                [opener, str(target)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            used_label = Path(opener).name if explicit_app and opener != shutil.which("xdg-open") else "the default Linux application"
            return f"Opened '{target}' with {used_label}."
        except Exception as exc:
            return f"Error: Could not open '{target}': {exc}"

    if act in ("info", "stat", "exists"):
        target = _resolve_user_path(path)
        if target is None or not target.exists():
            return f"Path does not exist: {path}"
        st = target.stat()
        kind = "Folder" if target.is_dir() else "File"
        dt_s = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        return f"{kind}: {target} | Size: {_format_size(st.st_size)} | Modified: {dt_s}"

    return (
        f"Error: Unknown file_manager action '{action}'. "
        "Valid actions: search, list, create_folder, create_file, append_file, read_file, open, move, copy, delete, info."
    )


if __name__ == "__main__":
    import tempfile

    print("=== Running file_manager self-tests ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        folder = root / "test_folder"
        fpath = folder / "notes.txt"
        moved = folder / "renamed.txt"

        # 1. Create folder, write file, append, read, info, list
        assert "Created folder" in file_manager("create_folder", path=str(folder))
        assert "Saved file" in file_manager("create_file", path=str(fpath), content="Hello GENO\n")
        assert "Appended" in file_manager("append_file", path=str(fpath), content="Line 2\n")
        read_out = file_manager("read_file", path=str(fpath))
        assert "Hello GENO" in read_out and "Line 2" in read_out, read_out
        assert "notes.txt" in file_manager("list", path=str(folder))
        assert "File:" in file_manager("info", path=str(fpath))
        print("[PASS] 1. create_folder, create_file, append_file, read_file, list, info")

        # 2. Fuzzy search (Arabic & English)
        ar_file = folder / "مناقشة_المشروع.txt"
        file_manager("create_file", path=str(ar_file), content="محتوى تجريبي")
        s_out = file_manager("search", query="مناقشه", search_path=str(root))
        assert "مناقشة_المشروع.txt" in s_out, s_out
        print("[PASS] 2. Fuzzy Arabic/English file search")

        # 3. Move & copy
        assert "Moved" in file_manager("move", path=str(fpath), destination=str(moved))
        copied = folder / "copy.txt"
        assert "Copied" in file_manager("copy", path=str(moved), destination=str(copied))
        print("[PASS] 3. move & copy")

        # 4. Protected directory guard
        assert "Refusing to delete protected" in file_manager("delete", path=str(Path.home()))
        print("[PASS] 4. Protected directory deletion guard")

    print("=== file_manager self-tests complete! ===")
