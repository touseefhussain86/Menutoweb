"""Menu-to-Website — command line version.

Usage:
    python cli.py menu_photo.jpg --name "Saffron Table" --whatsapp 923001234567
    python cli.py menu.pdf --out site.html --theme "#166534"

Reads a menu photo (or text-layer PDF), extracts items with OCR,
prints them, and writes a standalone restaurant website HTML file.
"""
import argparse
import os
import sys

from menu_engine import extract_menu_from_image_bytes, extract_pdf_text, generate_html, parse_menu_text


def main():
    ap = argparse.ArgumentParser(description="Menu photo -> restaurant website (HTML)")
    ap.add_argument("input", help="Menu image (jpg/png) or PDF")
    ap.add_argument("--name", default="Our Restaurant", help="Restaurant name")
    ap.add_argument("--tagline", default="Fresh, delicious food made with love.")
    ap.add_argument("--whatsapp", default="", help="WhatsApp number with country code, e.g. 923001234567")
    ap.add_argument("--address", default="")
    ap.add_argument("--hours", default="Open Daily")
    ap.add_argument("--theme", default="#b45309", help="Accent color hex, e.g. #b45309")
    ap.add_argument("--out", default="index.html", help="Output HTML file")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"File not found: {args.input}")
        sys.exit(1)

    with open(args.input, "rb") as f:
        data = f.read()

    if args.input.lower().endswith(".pdf"):
        text = extract_pdf_text(data)
        if not text.strip():
            print("PDF has no text layer (scanned). Use a clear photo instead.")
            sys.exit(1)
        items = parse_menu_text(text)
    else:
        items, _lines = extract_menu_from_image_bytes(data)

    print(f"\nExtracted {len(items)} items:")
    current = None
    for it in items:
        if it["category"] != current:
            current = it["category"]
            print(f"\n[{current}]")
        print(f"  {it['item']:<35} {it['price']}")

    if not items:
        print("\nNo items found. Try a clearer, straight-on photo with good light.")
        sys.exit(1)

    html_out = generate_html(items, {
        "name": args.name, "tagline": args.tagline, "whatsapp": args.whatsapp,
        "address": args.address, "hours": args.hours, "color": args.theme,
    })
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"\nWebsite written to: {args.out}")


if __name__ == "__main__":
    main()
