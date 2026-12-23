"""PDF text extraction with multiple backends + macOS VisionKit OCR.

Extraction chain (first success wins):
  1. pdftotext (poppler) — fast, good for native text
  2. mutool (mupdf)
  3. pdfminer (pdf2txt.py)
  4. ocrmypdf --sidecar (if -o flag)
  5. pdftoppm + tesseract (if -o flag)
  6. macOS VisionKit OCR (auto on macOS when text extraction yields nothing)

VisionKit: compiles a small Swift binary on first use (~3s), cached at
~/.cache/simple-rag/visionkit_ocr. Uses Vision framework's
VNRecognizeTextRequest — accurate, language-corrected, no tesseract needed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

VISIONKIT_BINARY_DIR = Path.home() / ".cache" / "simple-rag"
VISIONKIT_BINARY = VISIONKIT_BINARY_DIR / "visionkit_ocr"
SWIFT_SRC = Path(__file__).parent / "visionkit_ocr.swift"


def _is_macos() -> bool:
    return platform.system() == "Darwin"


def _has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


# -- VisionKit (macOS only) --

def _ensure_visionkit() -> Path | None:
    if not _is_macos():
        return None
    if VISIONKIT_BINARY.exists():
        return VISIONKIT_BINARY
    if not _has_cmd("swiftc"):
        return None
    if not SWIFT_SRC.exists():
        return None

    VISIONKIT_BINARY_DIR.mkdir(parents=True, exist_ok=True)
    print("  compiling VisionKit OCR helper (one-time)...", file=sys.stderr)
    r = _run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(VISIONKIT_BINARY)], timeout=60)
    if r.returncode != 0:
        print(f"  warn: swiftc failed: {r.stderr.strip()}", file=sys.stderr)
        return None
    VISIONKIT_BINARY.chmod(0o755)
    return VISIONKIT_BINARY


def visionkit_ocr(pdf_path: Path) -> str | None:
    binary = _ensure_visionkit()
    if binary is None:
        return None
    try:
        r = _run([str(binary), str(pdf_path)], timeout=300)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout
    except Exception:
        pass
    return None


# -- extraction backends --

def _has_text(out: Path) -> bool:
    return out.exists() and out.stat().st_size > 0 and bool(out.read_text(errors="ignore").strip())


def _try_pdftotext(pdf: Path, out: Path, layout: bool) -> bool:
    if not _has_cmd("pdftotext"):
        return False
    args = ["pdftotext"]
    if layout:
        args.append("-layout")
    args.extend([str(pdf), str(out)])
    r = _run(args)
    return r.returncode == 0 and _has_text(out)


def _try_mutool(pdf: Path, out: Path) -> bool:
    if not _has_cmd("mutool"):
        return False
    r = _run(["mutool", "draw", "-F", "txt", "-o", str(out), str(pdf)])
    return r.returncode == 0 and _has_text(out)


def _try_pdfminer(pdf: Path, out: Path, layout: bool) -> bool:
    if not _has_cmd("pdf2txt.py"):
        return False
    args = ["pdf2txt.py"]
    if layout:
        args.append("-L")
    args.append(str(pdf))
    r = _run(args)
    if r.returncode == 0 and r.stdout.strip():
        out.write_text(r.stdout)
        return True
    return False


def _try_ocrmypdf(pdf: Path, out: Path) -> bool:
    if not _has_cmd("ocrmypdf"):
        return False
    r = _run(["ocrmypdf", "--sidecar", str(out), "--skip-text", str(pdf), os.devnull])
    return r.returncode == 0 and _has_text(out)


def _try_tesseract_pipeline(pdf: Path, out: Path) -> bool:
    if not (_has_cmd("pdftoppm") and _has_cmd("tesseract")):
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        r = _run(["pdftoppm", "-r", "300", str(pdf), f"{tmpdir}/pg"])
        if r.returncode != 0:
            return False
        pages = sorted(Path(tmpdir).glob("pg*.ppm"))
        if not pages:
            return False
        text_parts = []
        for pg in pages:
            r = _run(["tesseract", str(pg), "stdout"])
            if r.returncode == 0 and r.stdout.strip():
                text_parts.append(r.stdout)
        if text_parts:
            out.write_text("\n".join(text_parts))
            return True
    return False


def _try_visionkit(pdf: Path, out: Path) -> bool:
    text = visionkit_ocr(pdf)
    if text:
        out.write_text(text)
        return True
    return False


def _decrypt(pdf: Path) -> bool:
    if not _has_cmd("qpdf"):
        return True
    r = _run(["qpdf", "--decrypt", "--replace-input", str(pdf)])
    return r.returncode == 0


# -- main extraction --

def extract_one(pdf: Path, *, layout: bool = False, ocr: bool = False) -> Path | None:
    """Extract text from a PDF. Chain: pdftotext → mutool → pdfminer →
    OCR fallback. OCR always runs as last resort when text extractors fail.
    Pass ocr=True to also try OCR when pdftotext returns empty (eager mode)."""
    out = pdf.with_suffix(".txt")

    # 1-3: text extractors
    if _try_pdftotext(pdf, out, layout):
        return out
    if _try_mutool(pdf, out):
        return out
    if _try_pdfminer(pdf, out, layout):
        return out

    # 4+: OCR fallback (always attempted when text extractors fail)
    # macOS: VisionKit first (best quality, no deps), then tesseract
    # Linux: ocrmypdf, then tesseract pipeline
    if _is_macos() and _try_visionkit(pdf, out):
        return out
    if _try_ocrmypdf(pdf, out):
        return out
    if _try_tesseract_pipeline(pdf, out):
        return out

    print(f"  warn: no text from {pdf.name}", file=sys.stderr)
    return None


def extract_text(pdf: Path, *, layout: bool = False, ocr: bool = False) -> str | None:
    """Extract text from a single PDF, return as string."""
    with tempfile.TemporaryDirectory(prefix="pdf2txt-") as tmpdir:
        td = Path(tmpdir)
        staged = td / pdf.name
        try:
            staged.symlink_to(pdf.resolve())
        except Exception:
            shutil.copy2(pdf, staged)

        result = extract_one(staged, layout=layout, ocr=ocr)
        if result and result.exists():
            return result.read_text(errors="ignore")
    return None


def process_directory(
    target: Path,
    *,
    layout: bool = False,
    ocr: bool = False,
    jobs: int | None = None,
) -> list[Path]:
    if not target.is_dir():
        print(f"not a directory: {target}", file=sys.stderr)
        return []

    if not _has_cmd("pdftotext"):
        print("error: 'pdftotext' not found. Install: brew install poppler", file=sys.stderr)
        sys.exit(127)

    pdfs = sorted(target.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs in {target}", file=sys.stderr)
        return []

    # decrypt
    if _has_cmd("qpdf"):
        print(f"=== decrypting ({len(pdfs)} files) ===", file=sys.stderr)
        unlocked = []
        for pdf in pdfs:
            if _decrypt(pdf):
                unlocked.append(pdf)
            else:
                print(f"  skip (encrypted): {pdf.name}", file=sys.stderr)
        pdfs = unlocked
    else:
        print("  warn: qpdf not found, skipping decrypt", file=sys.stderr)

    if not pdfs:
        print("nothing to extract.", file=sys.stderr)
        return []

    if jobs is None:
        try:
            jobs = os.cpu_count() or 4
        except Exception:
            jobs = 4

    print(f"=== extracting text ({len(pdfs)} files, {jobs} workers) ===", file=sys.stderr)
    results: list[Path] = []

    if jobs > 1 and len(pdfs) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(extract_one, pdf, layout=layout, ocr=ocr): pdf
                for pdf in pdfs
            }
            for fut in as_completed(futures):
                pdf = futures[fut]
                try:
                    out = fut.result()
                    if out:
                        results.append(out)
                        print(f"  ✓ {pdf.name}", file=sys.stderr)
                    else:
                        print(f"  ✗ {pdf.name}", file=sys.stderr)
                except Exception as e:
                    print(f"  ✗ {pdf.name}: {e}", file=sys.stderr)
    else:
        for pdf in pdfs:
            out = extract_one(pdf, layout=layout, ocr=ocr)
            if out:
                results.append(out)
                print(f"  ✓ {pdf.name}", file=sys.stderr)
            else:
                print(f"  ✗ {pdf.name}", file=sys.stderr)

    print(f"done. {len(results)} .txt files in {target}", file=sys.stderr)
    return results


# -- CLI --

def main():
    parser = argparse.ArgumentParser(
        prog="pdf2txt",
        description="Extract text from PDFs. Parallel. OCR fallback. macOS VisionKit.",
    )
    parser.add_argument("directory", nargs="?", default=".",
                        help="Directory containing PDFs (default: cwd)")
    parser.add_argument("-o", "--ocr", action="store_true",
                        help="Enable OCR fallback (ocrmypdf/tesseract)")
    parser.add_argument("-l", "--layout", action="store_true",
                        help="Preserve layout (columns/tables)")
    parser.add_argument("-j", "--jobs", type=int, default=None,
                        help="Parallel workers (default: all cores)")
    args = parser.parse_args()

    process_directory(
        Path(args.directory).resolve(),
        layout=args.layout,
        ocr=args.ocr,
        jobs=args.jobs,
    )
