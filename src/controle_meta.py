"""Controle van meta/feed.csv voor publicatie; exit 1 bij een fout."""
import csv
import json
import re
import sys

from PIL import Image

from .config import DATA_DIR

doel = DATA_DIR / "meta"
rijen = list(csv.DictReader((doel / "feed.csv").open(encoding="utf-8")))
status = json.loads((doel / "status.json").read_text(encoding="utf-8"))
fouten = []
if len({r["id"] for r in rijen}) != len(rijen):
    fouten.append("dubbele id's")
if over := {r["id"] for r in rijen} & set(status["verwacht_ids"]):
    fouten.append(f"verwachte auto's in de feed: {over}")
if over := {r["id"] for r in rijen} & set(status["handel_ids"]):
    fouten.append(f"handels- of exportauto's in de feed: {over}")
if status["laagste_score_verwacht"] < 0.85 or status["hoogste_score_beschikbaar"] > 0.6:
    fouten.append(f"herkenning 'wordt verwacht' twijfelt: {status['laagste_score_verwacht']} / {status['hoogste_score_beschikbaar']}")
for r in rijen:
    leeg = [k for k, v in r.items() if not v and k != "custom_label_3"]
    if leeg:
        fouten.append(f"{r['id']}: leeg {leeg}")
    if not re.fullmatch(r"[1-9]\d{3,5}\.00 EUR", r["price"]):
        fouten.append(f"{r['id']}: prijs {r['price']}")
    if "&amp;" in r["title"] + r["link"]:
        fouten.append(f"{r['id']}: html in {r['title']}")
    for veld, maat in (("image_link", (1080, 1080)), ("image[1].url", (1080, 1350))):
        p = doel / "beeld" / r[veld].rsplit("/", 1)[1]
        if not p.exists() or Image.open(p).size != maat:
            fouten.append(f"{r['id']}: {veld} ontbreekt of verkeerde maat")
print(len(rijen), "auto's,", len(fouten), "fouten", *fouten[:20], sep="\n" if fouten else " ")
sys.exit(bool(fouten) or not rijen)
