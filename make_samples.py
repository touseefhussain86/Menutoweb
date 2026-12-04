"""Generate 2 sample menu images (PIL-drawn menu cards) for testing/demo.

Also writes ground-truth JSON so OCR accuracy can be measured honestly.
Run: python make_samples.py
"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
os.makedirs(SAMPLES_DIR, exist_ok=True)

SERIF_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"
SERIF = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
SANS_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(path, size):
    return ImageFont.truetype(path, size)


MENU_1 = {
    "restaurant": "Saffron Table",
    "tagline": "Taste the Tradition",
    "sections": [
        ("Starters", [
            ("Chicken Wings", "Rs 450"),
            ("Dahi Bhallay", "Rs 250"),
            ("Chicken Corn Soup", "Rs 350"),
            ("Fresh Salad", "Rs 200"),
        ]),
        ("Karahi and Handi", [
            ("Chicken Karahi Half", "Rs 950"),
            ("Chicken Karahi Full", "Rs 1750"),
            ("Mutton Karahi Half", "Rs 1450"),
            ("Chicken Handi", "Rs 1100"),
            ("Daal Mash Fry", "Rs 450"),
        ]),
        ("Biryani and Rice", [
            ("Chicken Biryani", "Rs 350"),
            ("Mutton Biryani", "Rs 550"),
            ("Vegetable Pulao", "Rs 300"),
            ("Chicken Fried Rice", "Rs 450"),
        ]),
        ("Breads", [
            ("Tandoori Roti", "Rs 30"),
            ("Garlic Naan", "Rs 120"),
            ("Roghni Naan", "Rs 80"),
        ]),
        ("Desserts and Drinks", [
            ("Gulab Jamun", "Rs 250"),
            ("Kheer", "Rs 200"),
            ("Fresh Lime Soda", "Rs 150"),
            ("Mint Margarita", "Rs 250"),
        ]),
    ],
}

MENU_2 = {
    "restaurant": "Burger Barn",
    "tagline": "Smash. Stack. Devour.",
    "sections": [
        ("Burgers", [
            ("Classic Beef Burger", "Rs 550"),
            ("Zinger Burger", "Rs 450"),
            ("Double Smash Burger", "Rs 750"),
            ("Grilled Chicken Burger", "Rs 500"),
        ]),
        ("Pizzas", [
            ("Chicken Tikka Pizza", "Rs 899"),
            ("Cheese Lovers Pizza", "Rs 799"),
            ("BBQ Ranch Pizza", "Rs 999"),
        ]),
        ("Sides", [
            ("Loaded Fries", "Rs 350"),
            ("Chicken Strips", "Rs 450"),
            ("Onion Rings", "Rs 250"),
        ]),
        ("Shakes and Drinks", [
            ("Oreo Shake", "Rs 400"),
            ("Cold Coffee", "Rs 350"),
            ("Soft Drink", "Rs 120"),
        ]),
    ],
}


def draw_menu(menu, filename, bg, accent, text_color, title_font, head_font, item_font, price_font):
    W = 1000
    # measure height
    rows = sum(len(items) + 2 for _, items in menu["sections"])
    H = 220 + rows * 52 + 80
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([18, 18, W - 18, H - 18], outline=accent, width=4)

    d.text((W // 2, 70), menu["restaurant"], font=title_font, fill=accent, anchor="mm")
    d.text((W // 2, 125), menu["tagline"], font=item_font, fill=text_color, anchor="mm")
    d.line([(120, 165), (W - 120, 165)], fill=accent, width=2)

    y = 215
    for section, items in menu["sections"]:
        d.text((W // 2, y), section.upper(), font=head_font, fill=accent, anchor="mm")
        y += 48
        for name, price in items:
            d.text((90, y), name, font=item_font, fill=text_color, anchor="lm")
            # dot leaders
            name_w = d.textlength(name, font=item_font)
            price_w = d.textlength(price, font=price_font)
            x = 100 + name_w
            while x < W - 110 - price_w:
                d.text((x, y), ".", font=item_font, fill=text_color, anchor="lm")
                x += 14
            d.text((W - 90, y), price, font=price_font, fill=text_color, anchor="rm")
            y += 52
        y += 26

    path = os.path.join(SAMPLES_DIR, filename)
    img.save(path)
    return path


def main():
    p1 = draw_menu(
        MENU_1, "sample_menu_desi.png",
        bg=(255, 250, 243), accent=(146, 64, 14), text_color=(45, 27, 14),
        title_font=font(SERIF_BOLD, 54), head_font=font(SERIF_BOLD, 32),
        item_font=font(SERIF, 30), price_font=font(SANS_BOLD, 30),
    )
    p2 = draw_menu(
        MENU_2, "sample_menu_burgers.png",
        bg=(24, 24, 28), accent=(245, 158, 11), text_color=(245, 245, 245),
        title_font=font(SANS_BOLD, 54), head_font=font(SANS_BOLD, 32),
        item_font=font(SANS, 30), price_font=font(SANS_BOLD, 30),
    )

    truth = {}
    for menu, key in [(MENU_1, "sample_menu_desi.png"), (MENU_2, "sample_menu_burgers.png")]:
        truth[key] = [
            {"category": sec, "item": name, "price": price}
            for sec, items in menu["sections"] for name, price in items
        ]
    with open(os.path.join(SAMPLES_DIR, "ground_truth.json"), "w") as f:
        json.dump(truth, f, indent=2)

    print(f"Saved {p1}")
    print(f"Saved {p2}")
    print(f"Ground truth: {sum(len(v) for v in truth.values())} items total")


if __name__ == "__main__":
    main()
