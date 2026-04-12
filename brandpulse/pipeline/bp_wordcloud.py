from __future__ import annotations

import math
import random
import re


_NEGATIVE_WORDS = {
    "arrest","arrested","fraud","scam","lawsuit","sue","court","banned",
    "suspended","shutdown","hack","hacked","breach","leak","leaked","fine",
    "penalty","seize","seized","probe","investigation","charges","accused",
    "allegation","scandal","controversy","crisis","failed","failure","loss",
    "losses","crash","crashed","collapse","bankrupt","debt","default","layoff",
    "layoffs","fired","cut","cuts","decline","drop","fall","fell","plunge",
    "terrible","awful","pathetic","worst","disgusting","horrible","shocking",
    "outrage","outraged","furious","angry","frustrated","disappointed","refund",
    "cancel","cancelled","delayed","broken","bug","error","outage","blocked",
    "rejected","denied","ignored","crackdown","impersonation","cybercrime",
}

_POSITIVE_WORDS = {
    "excellent","brilliant","outstanding","exceptional","incredible","amazing",
    "love","perfect","great","best","fantastic","wonderful","innovative",
    "leading","trusted","award","growth","profit","surge","launch","success",
    "milestone","record","achievement","approved","safe","secure","trusted",
    "awareness","protection","fund","initiative","partnership","expansion",
}


def _word_color(word: str, sentiment_hint: str) -> str:
    w = word.lower()
    if w in _NEGATIVE_WORDS:
        return "#ff3d57"
    if w in _POSITIVE_WORDS:
        return "#00e87a"
    return "#c8ff00"


def generate_wordcloud_svg(
    topics: list[dict],
    brand: str = "",
    width: int = 800,
    height: int = 300,
    sentiment_hint: str = "neutral",
) -> str:
    from collections import Counter

    brand_tokens = set(brand.lower().split())
    _noise = {
        "the","and","to","in","of","a","an","is","it","for","on","with","this",
        "that","was","are","be","have","has","had","not","but","from","at","by",
        "they","we","you","i","my","your","their","its","also","just","more",
        "so","than","as","if","about","up","out","what","which","who","when",
        "how","all","been","were","he","she","his","her","our","will","would",
        "could","should","do","did","does","get","got","can","may","might",
        "per","week","search","interest","100","000","via","during","while",
        "said","says","say","over","after","before","into","then","now","here",
        "there","where","us","them","these","those","such","very","much","many",
        "some","any","other","still","well","back","even","most","only","first",
        "last","since","way","time","year","day","today","google","trends",
    }

    word_weights: Counter = Counter()

    for topic in topics:
        count = topic.get("count", 1)
        label = topic.get("label", "")
        top_words = topic.get("top_words", [])

        for word in re.split(r"[\s·\-/]+", label):
            w = word.strip().lower()
            if len(w) > 3 and w not in _noise and w not in brand_tokens:
                word_weights[word.strip()] += count

        for word in top_words:
            w = word.strip().lower()
            if len(w) > 3 and w not in _noise and w not in brand_tokens:
                word_weights[word.strip()] += count // 2

    if not word_weights:
        return ""

    max_w = max(word_weights.values())
    min_w = min(word_weights.values())
    rng = max(max_w - min_w, 1)

    def font_size(weight: int) -> int:
        normalized = (weight - min_w) / rng
        return int(16 + normalized * 40)

    words = sorted(word_weights.items(), key=lambda x: x[1], reverse=True)[:28]

    placed: list[dict] = []
    cx, cy = width // 2, height // 2
    random.seed(42)

    for word, weight in words:
        size = font_size(weight)
        char_w = size * 0.58
        word_w = len(word) * char_w
        word_h = size * 1.3

        placed_ok = False
        for attempt in range(300):
            angle = attempt * 0.45
            radius = attempt * 3.2
            x = cx + radius * math.cos(angle) - word_w / 2
            y = cy + radius * math.sin(angle) + size / 3

            if x < 8 or x + word_w > width - 8:
                continue
            if y < size or y > height - 8:
                continue

            overlap = False
            for p in placed:
                if (abs(x - p["x"]) < (word_w + p["w"]) / 2 + 6 and
                        abs(y - p["y"]) < (word_h + p["h"]) / 2 + 4):
                    overlap = True
                    break

            if not overlap:
                placed.append({
                    "x": x, "y": y, "w": word_w, "h": word_h,
                    "word": word, "size": size, "weight": weight,
                })
                placed_ok = True
                break

        if not placed_ok:
            x = random.randint(8, max(9, int(width - word_w - 8)))
            y = random.randint(size, height - 8)
            placed.append({
                "x": x, "y": y, "w": word_w, "h": word_h,
                "word": word, "size": size, "weight": weight,
            })

    svg_els = []
    for p in placed:
        color = _word_color(p["word"], sentiment_hint)
        opacity = round(0.45 + (p["weight"] / max_w) * 0.55, 2)
        weight_attr = "700" if p["size"] > 32 else "500"
        svg_els.append(
            f'<text x="{p["x"]:.1f}" y="{p["y"]:.1f}" '
            f'font-size="{p["size"]}" fill="{color}" opacity="{opacity}" '
            f'font-family="JetBrains Mono,monospace" font-weight="{weight_attr}">'
            f'{p["word"]}</text>'
        )

    body = "\n  ".join(svg_els)
    return (
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;height:{height}px;background:transparent;overflow:hidden;">'
        f'<rect width="{width}" height="{height}" fill="#0c0c1a" rx="6"/>'
        f'\n  {body}\n</svg>'
    )
