"""TOOL: vision_ocr_tool

Gives GENO real visual & document perception beyond DOM/AT-SPI2 code trees:
  1. Screen capture + Vision AI description & OpenCV/Tesseract OCR (`action="screen"`).
  2. Front webcam capture via OpenCV + Vision AI / OCR analysis (`action="camera"`).
  3. Open PDF / Word (`.pdf`, `.docx`, `.odt`, `.txt`, `.md`) reading & interpretation
     either from an explicit `file_path` or by auto-detecting the currently open
     document window on Linux (`action="document"`).
  4. Analyzing any existing image file on disk (`action="image"`).
"""

from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

log = logging.getLogger(__name__)

# Vision-capable model name prefixes/patterns that accept OpenAI-style `image_url` payloads
_VISION_MODEL_HINTS = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "o4-mini",
    "gemini-",
    "claude-3",
    "claude-4",
    "llama-4-",
    "llama-3.2-11b-vision",
    "llama-3.2-90b-vision",
    "pixtral",
    "qwen2-vl",
    "qwen2.5-vl",
    "qwen-vl",
    "llava",
    "minicpm-v",
    "grok-2-vision",
    "grok-4",
)

# Common Linux PDF / Word viewer process names inspected when auto-detecting open documents
_DOC_VIEWER_PROCS = (
    "evince",
    "papers",
    "okular",
    "atril",
    "xreader",
    "zathura",
    "mupdf",
    "soffice.bin",
    "libreoffice",
    "wps",
    "et",
    "wpp",
    "masterpdfeditor",
)

_DOC_EXTENSIONS = (".pdf", ".docx", ".odt", ".txt", ".md", ".rtf")


# Capture a single auto-exposed frame from the user's front webcam via OpenCV.
def capture_camera_frame(
    camera_index: int = 0,
    save_path: Optional[str] = None,
) -> Tuple[Path, Tuple[int, int]]:
    """Capture a photo from the front camera (`cv2.VideoCapture`) and save it as PNG."""
    try:
        import cv2  # type: ignore[import-untyped]
    except Exception as exc:
        raise RuntimeError(f"OpenCV (cv2) is required for camera capture: {exc}") from exc

    cap = cv2.VideoCapture(int(camera_index))
    if not cap or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(
            f"Could not open front camera (index={camera_index}). "
            "Check that a webcam is connected and not in use by another app."
        )

    frame = None
    try:
        # Warm up camera sensor so auto-exposure and white balance settle
        for _ in range(6):
            ok, candidate = cap.read()
            if ok and candidate is not None and candidate.size > 0:
                frame = candidate
    finally:
        cap.release()

    if frame is None:
        raise RuntimeError("Camera opened but failed to return a valid image frame.")

    if save_path:
        dest = Path(save_path).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        fd, tmp_name = tempfile.mkstemp(prefix="geno_cam_", suffix=".png")
        os.close(fd)
        dest = Path(tmp_name)

    if not cv2.imwrite(str(dest), frame):
        raise RuntimeError(f"Failed to save captured camera image to {dest}.")

    height, width = frame.shape[:2]
    return dest, (int(width), int(height))


# Check whether a model identifier supports OpenAI-compatible multimodal image_url messages.
def _is_vision_capable_model(model_name: str) -> bool:
    low = (model_name or "").strip().lower()
    return any(hint in low for hint in _VISION_MODEL_HINTS)


# Send an image to a configured Vision AI model (if available) and return its description.
def describe_image_with_ai(image_path: Path, prompt: str = "") -> Optional[str]:
    """Describe `image_path` via a Vision-capable LLM endpoint when available.

    Returns `None` gracefully if the active model is text-only or offline so the caller
    can fall back to local OpenCV + Tesseract OCR analysis without error.
    """
    if not image_path.is_file():
        return None

    try:
        from config import load_config

        cfg = load_config().llm
    except Exception:
        return None

    vision_model = (os.getenv("GENO_VISION_MODEL") or "").strip() or (cfg.model or "").strip()
    if not _is_vision_capable_model(vision_model):
        return None
    if not (cfg.api_key or "").strip() and "127.0.0.1" not in (cfg.base_url or "") and "localhost" not in (cfg.base_url or ""):
        return None

    try:
        from langchain_core.messages import HumanMessage
        from agent.langchain_agent import build_chat_model
        from dataclasses import replace

        raw_bytes = image_path.read_bytes()
        # Downscale very large images before base64 encoding to stay fast and low-token
        if len(raw_bytes) > 650_000:
            from PIL import Image
            import io

            with Image.open(image_path) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((1280, 1280), getattr(Image, "Resampling", Image).LANCZOS)
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=82)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                mime = "image/jpeg"
        else:
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            mime = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"

        question = (prompt or "").strip() or (
            "Describe clearly and concisely what you see in this image, including any key visible text."
        )
        v_cfg = replace(cfg, model=vision_model) if vision_model != cfg.model else cfg
        llm = build_chat_model(v_cfg)
        msg = HumanMessage(
            content=[
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]
        )
        resp = llm.invoke([msg])
        content = getattr(resp, "content", resp)
        text = content.strip() if isinstance(content, str) else str(content or "").strip()
        return text or None
    except Exception as exc:
        log.debug("Vision AI description unavailable (%s); falling back to local OCR.", exc)
        return None


# Inspect basic visual properties (dimensions, brightness) of a captured image using OpenCV/PIL.
def _summarize_image_metrics(image_path: Path) -> str:
    try:
        from PIL import Image, ImageStat

        with Image.open(image_path) as img:
            w, h = img.size
            gray = img.convert("L")
            mean_luma = float(ImageStat.Stat(gray).mean[0])
            lighting = "dark" if mean_luma < 65 else ("bright" if mean_luma > 185 else "normal lighting")
            return f"{w}x{h} ({lighting})"
    except Exception:
        return "captured image"


# Extract clean plain text from a `.docx` Word document using Python's standard library.
def _extract_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid .docx file: missing word/document.xml.")
        xml_bytes = zf.read("word/document.xml")

    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "p":
            runs = [t.text for t in elem.iter() if t.tag.split("}")[-1] == "t" and t.text]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)
    return "\n".join(paragraphs)


# Extract clean plain text from an `.odt` LibreOffice Writer document using Python's standard library.
def _extract_odt_text(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        if "content.xml" not in zf.namelist():
            raise ValueError("Invalid .odt file: missing content.xml.")
        xml_bytes = zf.read("content.xml")

    root = ET.fromstring(xml_bytes)
    lines: List[str] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in ("p", "h"):
            txt = "".join(elem.itertext()).strip()
            if txt:
                lines.append(txt)
    return "\n".join(lines)


# Extract text from a `.pdf` file via `pdftotext` (poppler-utils) or optional Python PDF libraries.
def _extract_pdf_text(path: Path) -> str:
    if shutil.which("pdftotext"):
        proc = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()

    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(path))
            pages = [(p.extract_text() or "").strip() for p in reader.pages[:40]]
            joined = "\n\n".join(p for p in pages if p)
            if joined:
                return joined
        except Exception:
            continue

    try:
        import fitz  # type: ignore[import-untyped]

        with fitz.open(str(path)) as doc:
            pages = [page.get_text("text").strip() for page in doc[:40]]
            joined = "\n\n".join(p for p in pages if p)
            if joined:
                return joined
    except Exception:
        pass

    return ""


# Extract readable text from PDF, Word (`.docx`), LibreOffice (`.odt`), or plain-text files.
def extract_document_text(file_path: Path, max_chars: int = 4000) -> Tuple[str, str]:
    """Read a PDF, Word, ODT, or text document and return `(extracted_text, doc_kind)`."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        text = _extract_pdf_text(file_path)
        kind = "PDF"
    elif ext == ".docx":
        text = _extract_docx_text(file_path)
        kind = "Word (.docx)"
    elif ext == ".odt":
        text = _extract_odt_text(file_path)
        kind = "LibreOffice (.odt)"
    elif ext in (".txt", ".md", ".csv", ".json", ".log", ".py", ".yaml", ".yml", ".xml", ".html"):
        text = file_path.read_text(encoding="utf-8", errors="replace")
        kind = f"Text ({ext})"
    else:
        raise ValueError(f"Unsupported document format '{ext}'. Supported: .pdf, .docx, .odt, .txt, .md.")

    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + f"\n... [truncated at {max_chars} chars]"
    return cleaned, kind


# Detect the currently open PDF or Word document on Linux by inspecting active viewer file descriptors.
def find_open_document_path() -> Optional[Path]:
    """Scan `/proc/<pid>/fd` of running PDF/Office viewers owned by this user to find an open document."""
    my_uid = getattr(os, "getuid", lambda: -1)()
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None

    candidates: List[Tuple[float, Path]] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if my_uid >= 0 and entry.stat().st_uid != my_uid:
                continue
            comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip().lower()
            if not any(v in comm for v in _DOC_VIEWER_PROCS):
                continue
            fd_dir = entry / "fd"
            if not fd_dir.is_dir():
                continue
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if " (deleted)" in target:
                    continue
                t_path = Path(target)
                if t_path.suffix.lower() in _DOC_EXTENSIONS and t_path.is_file():
                    if any(skip in str(t_path) for skip in ("/usr/share/", "/opt/", "/lib/", "/tmp/lu")):
                        continue
                    candidates.append((t_path.stat().st_mtime, t_path))
        except OSError:
            continue

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


# Public GENO tool entrypoint for visual screen/camera understanding and PDF/Word interpretation.
def vision_and_ocr_tool(
    action: str = "screen",
    prompt: str = "",
    file_path: str = "",
    camera_index: int = 0,
    save_path: str = "",
    max_chars: int = 4000,
) -> str:
    """Inspect the screen, capture a front-camera photo, or read/interpret a PDF or Word document.

    Supported actions:
        - `screen` / `screenshot` : Capture the screen silently, describe via Vision AI (if
                                    available), and extract visible text via OpenCV + Tesseract OCR.
        - `camera` / `webcam`     : Capture a photo from the front webcam via OpenCV and describe
                                    it via Vision AI (with local OCR + image summary fallback).
        - `document` / `pdf` / `word` : Extract & return text from `file_path` (`.pdf`, `.docx`,
                                    `.odt`, `.txt`, `.md`) or auto-detect the currently open PDF/Word
                                    file on Linux (falling back to screen OCR if open in browser).
        - `image`                 : Analyze an existing image at `file_path` via Vision AI + OCR.
    """
    act = (action or "screen").strip().lower()
    cap = max(500, min(int(max_chars or 4000), 12000))

    try:
        if act in ("screen", "screenshot", "see", "describe_screen"):
            from tools.screen_gui import capture_screenshot, run_ocr

            shot_path, dims = capture_screenshot(output_path=save_path or None)
            keep_file = bool(save_path)
            try:
                ai_desc = describe_image_with_ai(shot_path, prompt=prompt)
                line_boxes, _word_boxes, ocr_backend = run_ocr(shot_path)
                ocr_lines = [b.text.strip() for b in line_boxes if len(b.text.strip()) >= 2]
                ocr_text = "\n".join(ocr_lines[:250])
                if len(ocr_text) > cap:
                    ocr_text = ocr_text[:cap].rstrip() + "\n... [truncated]"

                parts = [f"Screen Capture ({dims[0]}x{dims[1]}):"]
                if keep_file:
                    parts.append(f"Saved to: {shot_path}")
                if ai_desc:
                    parts.append(f"Visual Description:\n{ai_desc}")
                if ocr_text:
                    parts.append(f"Visible Text ({ocr_backend}):\n{ocr_text}")
                elif not ai_desc:
                    parts.append("No readable text detected on screen.")
                return "\n\n".join(parts)
            finally:
                if not keep_file:
                    try:
                        shot_path.unlink()
                    except OSError:
                        pass

        if act in ("camera", "webcam", "photo", "capture_camera"):
            from tools.screen_gui import run_ocr

            cam_path, dims = capture_camera_frame(camera_index=camera_index, save_path=save_path or None)
            keep_file = bool(save_path)
            try:
                ai_desc = describe_image_with_ai(cam_path, prompt=prompt)
                metrics = _summarize_image_metrics(cam_path)
                ocr_text = ""
                try:
                    line_boxes, _w, _b = run_ocr(cam_path)
                    ocr_lines = [b.text.strip() for b in line_boxes if len(b.text.strip()) >= 2]
                    ocr_text = "\n".join(ocr_lines[:35])
                except Exception:
                    ocr_text = ""

                parts = [f"Front Camera Capture ({metrics}):"]
                if keep_file:
                    parts.append(f"Saved to: {cam_path}")
                if ai_desc:
                    parts.append(f"Visual Description:\n{ai_desc}")
                else:
                    parts.append(
                        "Note: Active LLM is text-only (set a vision model or GENO_VISION_MODEL for full scene description)."
                    )
                if ocr_text:
                    parts.append(f"Detected Text in Camera Frame:\n{ocr_text[:cap]}")
                return "\n\n".join(parts)
            finally:
                if not keep_file:
                    try:
                        cam_path.unlink()
                    except OSError:
                        pass

        if act in ("document", "read_document", "pdf", "word", "doc", "docx"):
            target_path: Optional[Path] = Path(file_path).expanduser() if (file_path or "").strip() else None
            auto_detected = False
            if target_path is None:
                target_path = find_open_document_path()
                auto_detected = target_path is not None

            if target_path is None:
                # Document may be displayed inside a browser tab or unsupported viewer — fall back to screen OCR
                screen_res = vision_and_ocr_tool(action="screen", prompt=prompt, max_chars=cap)
                return (
                    "No open local PDF/Word file descriptor was detected; fell back to reading the active screen:\n\n"
                    + screen_res
                )

            text, kind = extract_document_text(target_path, max_chars=cap)
            src_note = " (auto-detected open document)" if auto_detected else ""
            if not text:
                return (
                    f"Opened {kind} document '{target_path.name}'{src_note}, but it contains no selectable text "
                    "(it may be a scanned PDF). Use vision_ocr(action='screen') to read it visually via OCR."
                )
            return f"Document: {target_path.name} [{kind}]{src_note}\nPath: {target_path}\n\n{text}"

        if act in ("image", "analyze_image", "ocr_image"):
            if not (file_path or "").strip():
                return "Error: 'file_path' is required for action='image'."
            img_path = Path(file_path).expanduser()
            if not img_path.is_file():
                return f"Error: Image file not found: {img_path}"

            from tools.screen_gui import run_ocr

            ai_desc = describe_image_with_ai(img_path, prompt=prompt)
            line_boxes, _w, ocr_backend = run_ocr(img_path)
            ocr_lines = [b.text.strip() for b in line_boxes if len(b.text.strip()) >= 2]
            ocr_text = "\n".join(ocr_lines[:65])[:cap]

            parts = [f"Image Analysis ({img_path.name}, {_summarize_image_metrics(img_path)}):"]
            if ai_desc:
                parts.append(f"Visual Description:\n{ai_desc}")
            if ocr_text:
                parts.append(f"Extracted Text ({ocr_backend}):\n{ocr_text}")
            elif not ai_desc:
                parts.append("No text detected in image and active LLM is text-only.")
            return "\n\n".join(parts)

        return f"Error: Unknown vision_and_ocr_tool action '{action}'. Use 'screen', 'camera', 'document', or 'image'."
    except Exception as exc:
        return f"Error: {exc}"


if __name__ == "__main__":
    import sys
    import tempfile
    import zipfile

    print("=== Running vision_ocr self-tests ===")
    # 1. Validation checks
    assert "Error:" in vision_and_ocr_tool("unknown_action")
    assert "Error:" in vision_and_ocr_tool("image", file_path="/nonexistent/geno_missing.png")
    print("[PASS] 1. Validation & missing-file handling")

    # 2. Local `.docx` extraction self-test
    with tempfile.TemporaryDirectory() as tmpdir:
        docx_path = Path(tmpdir) / "sample.docx"
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>GENO Vision OCR Document Test</w:t></w:r></w:p></w:body>"
            "</w:document>"
        )
        with zipfile.ZipFile(docx_path, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
        out = vision_and_ocr_tool("document", file_path=str(docx_path))
        assert "GENO Vision OCR Document Test" in out, out
        print("[PASS] 2. Word (.docx) document text extraction")

    if "--live" in sys.argv:
        print("\n--- Live Screen OCR Description ---")
        print(vision_and_ocr_tool("screen", prompt="Describe what is on screen briefly."))
    else:
        print("\n(Run with `--live` to capture & analyze your live screen.)")
    print("=== vision_ocr self-tests complete! ===")
