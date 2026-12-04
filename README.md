# Menu-to-Website 🍽️

Turn a **photo of a paper menu** into a **ready restaurant website** in minutes:
OCR reads the items and prices, you fix anything in an editable table, and the
tool generates a single mobile-friendly `index.html` with a WhatsApp order
button on every dish.

Built for Touseef's restaurant website service — this tool makes delivery
~10× faster: the client sends a menu photo, you send back a live website.

## How it works

1. **Upload** a menu photo (JPG/PNG) or a PDF menu.
2. **OCR pipeline** (reused from DocuExtract Pro): OpenCV cleanup
   (grayscale → denoise → CLAHE contrast → adaptive binarization) +
   Tesseract OCR with word positions. Dark-background menus are
   auto-inverted. OCR runs twice (enhanced + plain) and the results are
   merged, because each pass catches words the other drops.
3. **Menu parsing**: prices are detected with patterns for `Rs. 450`,
   `450/-`, `PKR 1,250`, `$12` (case-insensitive — OCR often reads "RS"),
   category headings are detected from keywords / ALL-CAPS lines, and
   common digit confusions are fixed (`3O` → `30`, `S99` → `599`).
4. **Editable table**: correct any OCR mistakes, add/remove dishes,
   write descriptions.
5. **Generate**: one standalone HTML file (embedded CSS, responsive,
   hero + menu sections per category + WhatsApp order button per item +
   floating WhatsApp button + footer). Host it anywhere — Vercel,
   Netlify, GitHub Pages.

## How to run

```bash
pip install -r requirements.txt   # also needs tesseract-ocr installed
python make_samples.py            # optional: create the 2 sample menus
streamlit run app.py
```

Or double-click `run_app.bat` (Windows) / `./run_app.sh` (Linux/Mac).

Command line (batch use):

```bash
python cli.py menu_photo.jpg --name "Saffron Table" --whatsapp 923001234567 --out index.html
```

## Measured accuracy (on the 2 generated sample menus)

| Sample | Items | Names correct | Name + price correct |
|---|---|---|---|
| Desi menu (light) | 20 | 20/20 (100%) | 20/20 (100%) |
| Fast-food menu (dark) | 13 | 13/13 (100%) | 12/13 (92%) |

These are clean digital samples. Real photos (angle, shadows, glare) will
score lower — that's exactly why the editable table step exists. Always
proofread before generating.

## Selling notes 💰

- Pair with the existing restaurant website gig ($80 / $120 / $180):
  sell this as a **"Menu Digitization + Website"** package — client sends
  a menu photo on WhatsApp, you deliver a live ordering website.
- The generated site includes per-dish WhatsApp ordering, which local
  restaurants love (no app needed, orders land in their WhatsApp).
- Upsells: custom domain, online payments, table reservations,
  multi-page site, Google Maps embed, monthly menu updates.
- Delivery speed is the pitch: same-day website from one photo.

## Limitations (be honest with clients)

- OCR needs a **clear, straight-on, well-lit photo** of a printed menu.
  Blurry/angled/shadowy photos lose items — ask for a retake.
- **Handwritten menus won't work** (Tesseract reads printed text only).
- Fancy decorative fonts can confuse OCR; the editable table fixes the rest.
- PDF input works only when the PDF has a text layer; scanned PDFs should
  be sent as photos instead.
- Prices with multiple sizes on one line (Half/Full) may need manual fixing
  in the table — split them into two rows.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app (upload → edit → generate) |
| `menu_engine.py` | OCR + parsing + HTML generation (shared core) |
| `cli.py` | Command-line version |
| `make_samples.py` | Generates the 2 sample menu images + ground truth |
| `samples/` | Sample menus + `ground_truth.json` |
| `requirements.txt` / `packages.txt` | Python deps / system deps (Streamlit Cloud) |
