#!/usr/bin/env python3
"""
DeepSeek-OCR2 - CLI thống nhất
Hợp nhất: image, pdf, batch
Usage:
  python main.py image <path_ảnh> [--output dir] [--prompt document|free]
  python main.py pdf <path_pdf> [--output dir] [--prompt document|free]
  python main.py batch <path_thư_mục_ảnh> [--output dir] [--prompt document|free]
  python main.py serve [--port 8000]   # Chạy FastAPI
"""
import argparse
import sys
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cmd_image(args):
    """OCR 1 ảnh."""
    from api.ocr_service import ocr_image, PROMPT_DEFAULT, PROMPT_FREE_OCR
    prompt = PROMPT_FREE_OCR if args.prompt == "free" else PROMPT_DEFAULT
    result = ocr_image(args.input, prompt=prompt)
    out_dir = Path(args.output or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.md").write_text(result["markdown"], encoding="utf-8")
    if result.get("visualization_base64"):
        import base64
        (out_dir / "result_with_boxes.jpg").write_bytes(base64.b64decode(result["visualization_base64"]))
    print(f"Saved to {out_dir}/result.md")
    print(result["markdown"][:500] + "..." if len(result["markdown"]) > 500 else result["markdown"])


def cmd_pdf(args):
    """OCR PDF."""
    from api.ocr_service import ocr_pdf, PROMPT_DEFAULT, PROMPT_FREE_OCR
    prompt = PROMPT_FREE_OCR if args.prompt == "free" else PROMPT_DEFAULT
    data = Path(args.input).read_bytes()
    result = ocr_pdf(data, prompt=prompt)
    out_dir = Path(args.output or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(args.input).stem
    (out_dir / f"{name}.md").write_text(result["markdown"], encoding="utf-8")
    if result.get("layout_pdf_base64"):
        import base64
        (out_dir / f"{name}_layouts.pdf").write_bytes(base64.b64decode(result["layout_pdf_base64"]))
    print(f"Saved to {out_dir}/{name}.md")


def cmd_batch(args):
    """OCR thư mục ảnh."""
    from api.ocr_service import ocr_batch, PROMPT_DEFAULT, PROMPT_FREE_OCR
    prompt = PROMPT_FREE_OCR if args.prompt == "free" else PROMPT_DEFAULT
    folder = Path(args.input)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)
    images = [p.read_bytes() for p in paths]
    results = ocr_batch(images, prompt=prompt)
    out_dir = Path(args.output or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    for r, p in zip(results, paths):
        (out_dir / f"{p.stem}.md").write_text(r["markdown"], encoding="utf-8")
    print(f"Saved {len(results)} files to {out_dir}")


def cmd_serve(args):
    """Chạy FastAPI."""
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=args.port, reload=args.reload)


def main():
    parser = argparse.ArgumentParser(description="DeepSeek-OCR2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # image
    p_img = sub.add_parser("image", help="OCR 1 ảnh")
    p_img.add_argument("input", help="Đường dẫn ảnh")
    p_img.add_argument("--output", "-o", help="Thư mục output")
    p_img.add_argument("--prompt", choices=["document", "free"], default="document")
    p_img.set_defaults(func=cmd_image)

    # pdf
    p_pdf = sub.add_parser("pdf", help="OCR PDF")
    p_pdf.add_argument("input", help="Đường dẫn PDF")
    p_pdf.add_argument("--output", "-o", help="Thư mục output")
    p_pdf.add_argument("--prompt", choices=["document", "free"], default="document")
    p_pdf.set_defaults(func=cmd_pdf)

    # batch
    p_batch = sub.add_parser("batch", help="OCR thư mục ảnh")
    p_batch.add_argument("input", help="Đường dẫn thư mục chứa ảnh")
    p_batch.add_argument("--output", "-o", help="Thư mục output")
    p_batch.add_argument("--prompt", choices=["document", "free"], default="document")
    p_batch.set_defaults(func=cmd_batch)

    # serve
    p_serve = sub.add_parser("serve", help="Chạy API server")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    if args.cmd in ("image", "pdf", "batch"):
        from api.ocr_service import init_engine
        init_engine()
    args.func(args)


if __name__ == "__main__":
    main()
