"""Menu-to-Website — core engine.

Pipeline: menu photo -> OpenCV cleanup -> Tesseract OCR (with word
positions, so each printed line stays one line) -> menu parsing
(items, prices, categories) -> standalone restaurant website (HTML).

OCR approach reused from DocuExtract Pro: grayscale -> denoise ->
CLAHE contrast -> adaptive binarization -> Tesseract --psm 6.
"""
import html as html_lib
import io
import re
import urllib.parse

import cv2
import numpy as np
import pytesseract
from PIL import Image

# ---------------- image enhancement (from DocuExtract Pro) ----------------

def enhance_for_ocr(bgr: np.ndarray) -> np.ndarray:
    """Clean a menu photo so OCR works better."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    binary = cv2.adaptiveThreshold(
        contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 12,
    )
    return binary


def _prep_image(bgr: np.ndarray, enhance: bool) -> np.ndarray:
    """Prepare an image for OCR.

    Dark-background menus (light text) are inverted first — the same
    fix DocuExtract Pro uses for dark slides. Small images are upscaled
    2x, which noticeably improves Tesseract on menu photos.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if gray.mean() < 127:  # dark background -> invert to dark-on-light
        gray = 255 - gray
    if gray.shape[1] < 1500:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    if not enhance:
        return gray
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)
    return cv2.adaptiveThreshold(
        contrast, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 12,
    )


def ocr_lines_from_image(bgr: np.ndarray, enhance: bool = True):
    """OCR with word positions; returns a list of text lines (top to bottom)."""
    img = _prep_image(bgr, enhance)
    data = pytesseract.image_to_data(
        Image.fromarray(img), config="--psm 6", output_type=pytesseract.Output.DICT
    )
    lines = {}
    order = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if not word or int(data["conf"][i]) < 30:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append((data["left"][i], word))
    out = []
    for key in order:
        words = [w for _, w in sorted(lines[key])]
        out.append(" ".join(words))
    return out


def ocr_lines_from_pil(pil_img: Image.Image, enhance: bool = True):
    bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    return ocr_lines_from_image(bgr, enhance=enhance)


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Read the text layer of a PDF menu (exact when the PDF is digital)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


# ---------------- menu parsing ----------------

# Price patterns seen on real menus:
#   Rs. 450 | Rs 450/- | PKR 1,250 | 450/- | $12 | 12.99 | 850
# Tesseract often reads "Rs" as "RS", so matching is case-insensitive.
_PRICE_RE = re.compile(
    r"(?:Rs\.?|PKR|\$|£|€)?\s*(\d{1,3}(?:,\d{3})+|\d{2,6})(?:\.\d{1,2})?\s*(?:/-)?\s*$",
    re.IGNORECASE,
)
_PRICE_ANYWHERE_RE = re.compile(
    r"(?:Rs\.?|PKR|\$|£|€)\s*(\d{1,3}(?:,\d{3})+|\d{1,6})(?:\.\d{1,2})?\s*(?:/-)?"
    r"|(\d{1,3}(?:,\d{3})+|\d{2,6})\s*/-"
    r"|\b(\d{1,3}(?:,\d{3})+|\d{3,6})\b(?=\s*$)",
    re.IGNORECASE,
)

# Common OCR digit confusions inside price tokens: 3O->30, S99->599, B99->899
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "S": "5", "s": "5", "B": "8",
                            "l": "1", "L": "1", "I": "1", "Z": "2", "z": "2", "G": "6"})
_CURRENCY_TOKEN_RE = re.compile(r"(?i)^(rs\.?|pkr|\$|£|€)$")


def _fix_price_digits(token: str) -> str:
    """Fix letter-for-digit OCR errors in a token that contains a digit."""
    if any(c.isdigit() for c in token):
        return token.translate(_DIGIT_FIX)
    return token

_CATEGORY_KEYWORDS = [
    "starter", "appetizer", "soup", "salad", "bbq", "barbecue", "karahi",
    "handi", "biryani", "rice", "main", "continental", "chinese", "desi",
    "burger", "pizza", "sandwich", "wrap", "roll", "kebab", "tikka",
    "bread", "naan", "roti", "dessert", "sweet", "drink", "beverage",
    "juice", "shake", "tea", "coffee", "breakfast", "lunch", "dinner",
    "special", "deal", "combo", "side", "fries", "pasta", "steak",
    "seafood", "fish", "chicken", "mutton", "beef", "vegetarian", "veg",
    "kids", "family", "platter", "menu", "chef",
]

_DOT_LEADER_RE = re.compile(r"[.\-_=~•·]{3,}")
_JUNK_LINE_RE = re.compile(r"^[\W_]+$")


def _clean_name(text: str) -> str:
    text = _DOT_LEADER_RE.sub(" ", text)
    text = re.sub(r"[^A-Za-z0-9 &'\-()]", " ", text)  # drop stray OCR symbols (€ etc.)
    text = re.sub(r"\s+", " ", text).strip(" .,-–—:|")
    # drop a stray currency token left at the end (OCR split "Rs" from price)
    text = re.sub(r"(?i)\s+(rs\.?|pkr|\$|£|€)$", "", text)
    # drop trailing dot-leader junk tokens like "cece" / "eee"
    parts = text.split()
    while parts:
        t = parts[-1].lower()
        alternating = len(t) >= 4 and t == (t[:2] * (len(t) // 2) + t[: len(t) % 2])
        repeated = len(t) >= 3 and len(set(t)) == 1
        if alternating or repeated:
            parts.pop()
        else:
            break
    return " ".join(parts).strip()


def _find_price(line: str):
    """Return (price_text, name_part) if the line carries a price, else (None, line)."""
    # fix digit confusions in the final token first (e.g. "RS 3O" -> "RS 30").
    # If the token before it is a currency marker, fix unconditionally
    # (e.g. "RS LZO" -> "RS 120" even though LZO contains no digit).
    tokens = line.split()
    if len(tokens) >= 2 and _CURRENCY_TOKEN_RE.match(tokens[-2]):
        tokens[-1] = tokens[-1].translate(_DIGIT_FIX)
        line = " ".join(tokens)
    elif len(tokens) >= 2:
        tokens[-1] = _fix_price_digits(tokens[-1])
        line = " ".join(tokens)
    m = _PRICE_RE.search(line)
    if m:
        price = m.group(0).strip()
        name = line[: m.start()].strip()
        # guard: a lone number line (page number, phone) is not an item
        if len(_clean_name(name)) >= 2:
            return price, name
    m = _PRICE_ANYWHERE_RE.search(line)
    if m:
        price = m.group(0).strip()
        name = line[: m.start()].strip()
        if len(_clean_name(name)) >= 2:
            return price, name
    return None, line


def _looks_like_category(line: str) -> bool:
    text = _clean_name(line)
    if not text or len(text) > 45:
        return False
    if any(c.isdigit() for c in text):  # headings don't carry numbers/prices
        return False
    words = text.split()
    if len(words) > 5:
        return False
    lower = text.lower().rstrip(":")
    if any(k in lower for k in _CATEGORY_KEYWORDS):
        return True
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7 and len(words) <= 4:
        return True
    if text.endswith(":") and len(words) <= 4:
        return True
    return False


def parse_menu(lines):
    """Parse OCR lines into menu items.

    Returns a list of dicts: {category, item, description, price}.
    """
    items = []
    category = "Menu"
    for raw in lines:
        line = raw.strip()
        if not line or _JUNK_LINE_RE.match(line):
            continue
        price, name_part = _find_price(line)
        if price is not None:
            name = _clean_name(name_part)
            if len(name) < 2:
                continue
            # normalize price display: keep currency if present, else add Rs
            p = price.strip()
            if not re.match(r"(?i)(rs|pkr|\$|£|€)", p):
                p = f"Rs {p}"
            p = re.sub(r"\s+", " ", p).replace("/-", "").strip()
            items.append({
                "category": category,
                "item": name.title() if name.isupper() else name,
                "description": "",
                "price": p,
            })
            continue
        if _looks_like_category(line):
            category = _clean_name(line).rstrip(":").title()
            continue
        # possible description of the previous item (longer sentence-like line)
        if items and len(line.split()) >= 5 and not items[-1]["description"]:
            items[-1]["description"] = _clean_name(line)
    return items


def parse_menu_text(text: str):
    return parse_menu(text.splitlines())


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _price_number(price: str) -> str:
    m = re.search(r"[\d,]+", price or "")
    return m.group(0).replace(",", "") if m else ""


def _edit_distance(a: str, b: str) -> int:
    """Small Levenshtein for fuzzy OCR-name matching."""
    if abs(len(a) - len(b)) > 3:
        return 99
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def merge_items(primary, secondary):
    """Merge items from two OCR passes.

    Each pass loses different words (dot leaders eat a word in one pass
    but not the other), so items are matched by name, or by same price +
    one name being a prefix of the other. The longer name wins; a priced
    version beats an unpriced one.
    """
    merged = [dict(it) for it in primary]
    for it in secondary:
        key = _norm_key(it["item"])
        match = None
        for m in merged:
            mkey = _norm_key(m["item"])
            if key == mkey:
                match = m
                break
            same_price = _price_number(it["price"]) and _price_number(it["price"]) == _price_number(m["price"])
            prefix = key.startswith(mkey) or mkey.startswith(key)
            fuzzy = len(key) >= 6 and _edit_distance(key, mkey) <= 2
            if same_price and (prefix or fuzzy) and len(min(key, mkey, key=len)) >= 4:
                match = m
                break
        if match is None:
            merged.append(dict(it))
        else:
            if len(it["item"]) > len(match["item"]):
                match["item"] = it["item"]
                match["category"] = it["category"]
            if not _price_number(match["price"]) and _price_number(it["price"]):
                match["price"] = it["price"]
            if not match.get("description") and it.get("description"):
                match["description"] = it["description"]
    # unify near-identical category spellings from the two OCR passes
    # (e.g. "Karaht And Handi" vs "Karahti And Handi" -> one section)
    canonical = []
    for it in merged:
        cat = it["category"]
        found = None
        for c in canonical:
            if _norm_key(c) == _norm_key(cat) or (
                len(_norm_key(cat)) >= 6 and _edit_distance(_norm_key(c), _norm_key(cat)) <= 2
            ):
                found = c
                break
        if found is None:
            canonical.append(cat)
        else:
            it["category"] = found
    return merged


def extract_menu_from_image_bytes(file_bytes: bytes, enhance: bool = True):
    """Full pipeline for an uploaded image. Returns (items, raw_lines).

    Runs OCR twice (enhanced + plain) and merges the parsed items —
    each pass catches words the other drops.
    """
    pil = Image.open(io.BytesIO(file_bytes))
    lines_a = ocr_lines_from_pil(pil, enhance=True)
    lines_b = ocr_lines_from_pil(pil, enhance=False)
    items = merge_items(parse_menu(lines_a), parse_menu(lines_b))
    lines = lines_a if len(lines_a) >= len(lines_b) else lines_b
    if not items:  # last-resort fallback: plain OCR text
        bgr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        img = _prep_image(bgr, enhance)
        text = pytesseract.image_to_string(Image.fromarray(img), config="--psm 6")
        lines = [l for l in text.splitlines() if l.strip()]
        items = parse_menu(lines)
    return items, lines


# ---------------- website generation ----------------

def _wa_link(number: str, message: str) -> str:
    digits = re.sub(r"\D", "", number or "")
    if not digits:
        return "#"
    return f"https://wa.me/{digits}?text={urllib.parse.quote(message)}"


def generate_html(items, details: dict) -> str:
    """Build a standalone, mobile-responsive restaurant website.

    details keys: name, tagline, whatsapp, address, hours, color (hex).
    Design language follows the Saffron Table demo (warm cream, serif
    headings, card grid) with the accent color swapped per restaurant.
    """
    name = html_lib.escape(details.get("name") or "Our Restaurant")
    tagline = html_lib.escape(details.get("tagline") or "Fresh, delicious food made with love.")
    whatsapp = details.get("whatsapp") or ""
    address = html_lib.escape(details.get("address") or "")
    hours = html_lib.escape(details.get("hours") or "Open Daily")
    color = details.get("color") or "#b45309"
    if not re.match(r"^#[0-9a-fA-F]{6}$", color):
        color = "#b45309"

    # group items by category, preserving order
    categories = []
    grouped = {}
    for it in items:
        cat = (it.get("category") or "Menu").strip() or "Menu"
        if cat not in grouped:
            grouped[cat] = []
            categories.append(cat)
        grouped[cat].append(it)

    sections = []
    nav_links = []
    for cat in categories:
        anchor = re.sub(r"[^a-z0-9]+", "-", cat.lower()).strip("-") or "menu"
        nav_links.append(f'<li><a href="#{anchor}">{html_lib.escape(cat)}</a></li>')
        cards = []
        for it in grouped[cat]:
            item_name = html_lib.escape(str(it.get("item", "")).strip())
            desc = html_lib.escape(str(it.get("description", "")).strip())
            price = html_lib.escape(str(it.get("price", "")).strip())
            order_msg = f"Assalam o Alaikum! I would like to order: {it.get('item','')} ({it.get('price','')})"
            wa = _wa_link(whatsapp, order_msg)
            desc_html = f"<p>{desc}</p>" if desc else ""
            cards.append(
                f'<div class="card"><h3>{item_name}</h3>{desc_html}'
                f'<div class="price">{price}</div>'
                f'<a class="order-btn" href="{wa}" target="_blank" rel="noopener">Order on WhatsApp</a></div>'
            )
        sections.append(
            f'<section class="section" id="{anchor}"><h2>{html_lib.escape(cat)}</h2>'
            f'<div class="cards">{"".join(cards)}</div></section>'
        )

    general_wa = _wa_link(whatsapp, f"Assalam o Alaikum! I want to place an order at {details.get('name','')}.")
    visit_bits = [b for b in [hours, address] if b]
    visit_html = "<br>".join(visit_bits)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{name} — Menu &amp; Online Ordering</title>
<style>
  *{{margin:0;padding:0;box-sizing:border-box;font-family:Georgia,'Times New Roman',serif}}
  body{{background:#fffaf3;color:#2d1b0e}}
  nav{{display:flex;justify-content:space-between;align-items:center;padding:20px 6%;background:#fffaf3;position:sticky;top:0;z-index:10;box-shadow:0 2px 10px rgba(0,0,0,.06)}}
  .logo{{font-size:26px;font-weight:bold;color:{color}}}
  nav ul{{display:flex;gap:24px;list-style:none;flex-wrap:wrap}}nav a{{color:#57534e;text-decoration:none;font-family:Arial;font-size:15px}}
  .btn{{background:{color};color:#fff;padding:12px 26px;border-radius:30px;text-decoration:none;font-family:Arial;font-weight:bold;white-space:nowrap}}
  .hero{{padding:90px 6%;background:linear-gradient(120deg,#2d1b0e,{color});color:#fff;text-align:center}}
  .hero h1{{font-size:52px}}.hero p{{margin:18px auto 30px;max-width:560px;color:#fde68a;font-size:18px}}
  .section{{padding:70px 6%}}.section h2{{font-size:34px;text-align:center;margin-bottom:34px;color:{color}}}
  .cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}}
  .card{{background:#fff;border:1px solid #fde68a;border-radius:16px;padding:26px;text-align:center;display:flex;flex-direction:column}}
  .card h3{{margin-bottom:8px}}.card p{{color:#78716c;font-family:Arial;font-size:14px;flex:1}}
  .price{{color:{color};font-weight:bold;font-size:20px;margin:10px 0;font-family:Arial}}
  .order-btn{{background:#25d366;color:#fff;padding:10px 18px;border-radius:24px;text-decoration:none;font-family:Arial;font-weight:bold;font-size:14px;display:inline-block}}
  .wa-float{{position:fixed;right:20px;bottom:20px;background:#25d366;color:#fff;width:60px;height:60px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:28px;text-decoration:none;box-shadow:0 6px 18px rgba(0,0,0,.25);z-index:20}}
  footer{{padding:30px 6%;background:#2d1b0e;color:#fde68a;text-align:center;font-family:Arial}}
  @media (max-width:820px){{
    nav{{flex-wrap:wrap;gap:14px;padding:16px 5%}}
    nav ul{{order:3;width:100%;justify-content:center;gap:16px}}
    .logo{{font-size:22px}}
    .btn{{padding:10px 20px}}
    .hero{{padding:56px 5%}}
    .hero h1{{font-size:34px}}
    .hero p{{font-size:16px}}
    .section{{padding:48px 5%}}
    .section h2{{font-size:27px}}
    .cards{{grid-template-columns:1fr}}
  }}
  @media (min-width:821px) and (max-width:1024px){{.cards{{grid-template-columns:repeat(2,1fr)}}}}
</style>
</head>
<body>
<nav><div class="logo">{name}</div>
<ul>{''.join(nav_links)}</ul>
<a class="btn" href="{general_wa}" target="_blank" rel="noopener">Order Now</a></nav>
<section class="hero">
<h1>{name}</h1>
<p>{tagline}</p>
<a class="btn" href="#{re.sub(r'[^a-z0-9]+', '-', categories[0].lower()).strip('-') if categories else 'menu'}">View Menu</a>
</section>
{''.join(sections)}
<section class="section"><h2>Visit Us</h2>
<p style="text-align:center;font-family:Arial;color:#57534e">{visit_html}</p></section>
<footer>{name} • Order on WhatsApp for takeaway &amp; delivery</footer>
<a class="wa-float" href="{general_wa}" target="_blank" rel="noopener" aria-label="Order on WhatsApp">💬</a>
</body>
</html>"""
