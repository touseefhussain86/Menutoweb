"""Menu-to-Website — Streamlit app.

Upload a photo of a paper menu -> OCR extracts items & prices ->
fix anything in the editable table -> generate a ready restaurant
website (single HTML file) with WhatsApp ordering buttons.
"""
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from menu_engine import extract_menu_from_image_bytes, extract_pdf_text, generate_html, parse_menu_text

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = {
    "Sample 1 — Desi menu (Saffron Table)": os.path.join(HERE, "samples", "sample_menu_desi.png"),
    "Sample 2 — Fast food menu (Burger Barn)": os.path.join(HERE, "samples", "sample_menu_burgers.png"),
}
THEME_PRESETS = {
    "Saffron Amber": "#b45309",
    "Deep Green": "#166534",
    "Royal Maroon": "#881337",
    "Ocean Blue": "#1d4ed8",
    "Charcoal": "#374151",
}

st.set_page_config(page_title="Menu-to-Website", page_icon="🍽️", layout="wide")
st.title("🍽️ Menu-to-Website")
st.caption("Photo of a paper menu → OCR → editable menu → ready restaurant website with WhatsApp ordering.")

# ---------------- step 1: get a menu ----------------
st.header("1) Upload a menu photo")
col_up, col_sample = st.columns([2, 1])
with col_up:
    uploaded = st.file_uploader("Menu photo (JPG/PNG) or PDF menu", type=["jpg", "jpeg", "png", "pdf"])
with col_sample:
    sample_choice = st.selectbox("…or load a sample menu", ["—"] + list(SAMPLES.keys()))
    load_sample = st.button("Load sample menu")

file_bytes, file_name = None, None
if uploaded is not None:
    file_bytes, file_name = uploaded.getvalue(), uploaded.name
elif load_sample and sample_choice != "—":
    path = SAMPLES[sample_choice]
    if os.path.exists(path):
        with open(path, "rb") as f:
            file_bytes, file_name = f.read(), os.path.basename(path)
    else:
        try:
            import make_samples
            make_samples.main()
            with open(path, "rb") as f:
                file_bytes, file_name = f.read(), os.path.basename(path)
        except Exception:
            st.warning("Sample not found. Run `python make_samples.py` first.")

if file_bytes and st.session_state.get("last_file") != file_name:
    st.session_state["last_file"] = file_name
    with st.spinner("Reading the menu with OCR…"):
        if file_name.lower().endswith(".pdf"):
            text = extract_pdf_text(file_bytes)
            if text.strip():
                items = parse_menu_text(text)
                st.session_state["raw_lines"] = [l for l in text.splitlines() if l.strip()]
            else:
                items = []
                st.session_state["raw_lines"] = []
                st.error("This PDF has no text layer (it's a scan). Please upload a clear photo of the menu instead.")
        else:
            items, lines = extract_menu_from_image_bytes(file_bytes)
            st.session_state["raw_lines"] = lines
    st.session_state["items"] = items
    if items:
        st.success(f"Found {len(items)} menu items. Check and fix them in the table below.")
    elif file_name.lower().endswith((".jpg", ".jpeg", ".png")):
        st.warning("No items detected. Try a clearer, straight-on photo with good light.")

if file_bytes and not file_name.lower().endswith(".pdf"):
    st.image(file_bytes, caption=file_name, width=420)

# ---------------- step 2: editable menu table ----------------
st.header("2) Check & fix the menu")
st.caption("OCR is good but not perfect — correct names/prices here, add or delete rows. Everything below updates the website.")
items = st.session_state.get("items", [])
df = pd.DataFrame(items, columns=["category", "item", "description", "price"]) if items else pd.DataFrame(
    columns=["category", "item", "description", "price"]
)
edited = st.data_editor(
    df,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "category": st.column_config.TextColumn("Category", width="medium"),
        "item": st.column_config.TextColumn("Item", width="large"),
        "description": st.column_config.TextColumn("Description (optional)", width="large"),
        "price": st.column_config.TextColumn("Price", width="small"),
    },
    key="menu_editor",
)
clean_items = [
    {"category": str(r["category"]).strip() or "Menu", "item": str(r["item"]).strip(),
     "description": str(r["description"]).strip(), "price": str(r["price"]).strip()}
    for _, r in edited.iterrows() if str(r["item"]).strip()
]

with st.expander("Raw OCR text (for debugging)"):
    st.text("\n".join(st.session_state.get("raw_lines", [])) or "—")

# ---------------- step 3: restaurant details ----------------
st.header("3) Restaurant details")
c1, c2 = st.columns(2)
with c1:
    r_name = st.text_input("Restaurant name", value="Saffron Table")
    r_tagline = st.text_input("Tagline", value="Taste the Tradition")
    r_whatsapp = st.text_input("WhatsApp number (with country code, e.g. 923001234567)", value="")
with c2:
    r_address = st.text_input("Address", value="")
    r_hours = st.text_input("Opening hours", value="Open Daily 12 PM – 12 AM")
    preset = st.selectbox("Theme color", list(THEME_PRESETS.keys()) + ["Custom…"])
    r_color = THEME_PRESETS[preset] if preset != "Custom…" else st.color_picker("Pick a color", "#b45309")

# ---------------- step 4: generate ----------------
st.header("4) Generate the website")
if st.button("🚀 Generate Website", type="primary", disabled=not clean_items):
    details = {
        "name": r_name, "tagline": r_tagline, "whatsapp": r_whatsapp,
        "address": r_address, "hours": r_hours, "color": r_color,
    }
    st.session_state["html"] = generate_html(clean_items, details)

html_out = st.session_state.get("html")
if html_out:
    st.success("Website generated! Preview below — download the single HTML file and host it anywhere (Vercel, Netlify, GitHub Pages).")
    st.download_button("⬇️ Download index.html", data=html_out, file_name="index.html", mime="text/html")
    components.html(html_out, height=700, scrolling=True)
elif not clean_items:
    st.info("Upload a menu (or load a sample) to enable website generation.")
