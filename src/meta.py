"""Meta-catalogus voor Eurocars: alleen beschikbare personenauto's, met per auto een staand en een vierkant beeld.

Draait na src.main en gebruikt diens feed.xml (brandstof).
De beelden tonen foto 1 zoals Eurocars hem plaatst, met hun opdruk en altijd helemaal in beeld (niets bijgesneden).
"Wordt verwacht" staat nergens in de HTML, alleen in foto 1: als sticker linksboven of als zwarte plaat.
Beelden: 4:5 (1080 x 1350) voor de tijdlijn, via de tag ASPECT_RATIO_4_5_PREFERRED; 1:1 als standaardbeeld.

Gebruik: python -m src.meta   -> DATA_DIR/meta/feed.csv, beeld/*.jpg, status.json
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache

import cv2
import httpx
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageFont

from .config import ASSETS, DATA_DIR, FEED_PATH, HTTP_DELAY, HTTP_TIMEOUT, LISTING_URL, PUBLIC_BASE_URL, USER_AGENT
from .feed import engine
from .scraper import parse_detail

ONTWERP = "D5"  # ophogen bij een wijziging in het ontwerp: dan krijgen alle beelden een nieuwe naam
MIN_DEEL = 0.95  # minder dan dit deel van de beschikbare auto's: niet publiceren
HANDEL = re.compile(r"bestemd voor (?:de )?(?:handel|opkopers|export)", re.I)  # zonder garantie, voor handelaren: niet adverteren
DREMPEL = 0.7  # herkenning "wordt verwacht": raak is 0,97 of hoger, de rest hooguit 0,5 (8-12-2026)
A = ASSETS / "meta"
DOEL = DATA_DIR / "meta"

ORANJE, BLAUW, DONKER, GRIJS, WIT = "#EE7330", "#1D2732", "#121921", "#4A5763", "#FFFFFF"
BRANDSTOF = {"gasoline": "Benzine", "diesel": "Diesel", "electric": "Elektrisch", "hybrid": "Hybride",
             "plug-in_hybrid": "Plug-in hybride", "lpg": "LPG", "natural_gas": "CNG"}
PRIJSKLASSEN = (15000, 20000, 25000, 35000)


def get(c: httpx.Client, url: str) -> httpx.Response:
    for poging in range(3):
        try:
            r = c.get(url)
            r.raise_for_status()
            return r
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404 or poging == 2:
                raise
        except httpx.HTTPError:
            if poging == 2:
                raise
        time.sleep(3 * (poging + 1))
    raise RuntimeError("onbereikbaar")


# ---------- welke auto's ----------

def tekst_van(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def kaart(k: str) -> dict | None:
    m = re.search(r'href="(https://www\.eurocars\.nl/aanbod/[a-z0-9-]+-(\d+)/)\?([^"]*)"', k)
    if not m:
        return None
    vind = lambda p: (tekst_van(x.group(1)) if (x := re.search(p, k)) else "")  # noqa: E731
    info = re.search(r"class=supply-item__content_info>(.*?)</div>", k)
    delen = [tekst_van(x) for x in re.findall(r"<span[^>]*>(.*?)</span>", info.group(1))] if info else []
    prijs = re.search(r'supply-item__content_price--price">\s*(?:€|&euro;)\s*([\d.]+)(.*?)</div>', k)
    img = re.search(r"<img [^>]*?src=(\S+)", k)
    return {"id": m[2], "url": m[1], "query": html.unescape(m[3]),
            "naam": vind(r'class="supply-item__content_title">(.*?)</h4>'), "type": vind(r"class=h5>(.*?)</p>"),
            "km": next((int(re.sub(r"\D", "", d)) for d in delen if d.endswith("km")), None),
            "jaar": next((d for d in delen if re.fullmatch(r"(19|20)\d\d", d)), None),
            "bak": next((d for d in delen if d in ("Automaat", "Handgeschakeld")), None),
            "vestiging": vind(r"class=supply_item__store-name>(.*?)</span>"),
            "prijs": int(prijs[1].replace(".", "")) if prijs else None, "btw": tekst_van(prijs[2]) if prijs else None,
            "foto": img[1] if img else None}


def lijst(c: httpx.Client) -> tuple[dict[str, dict], str, int]:
    """Alle personenauto's van de site, met de Google-score en het aantal reviews die de site noemt."""
    autos: dict[str, dict] = {}
    n, laatste, score, reviews = 1, 1, "", 0
    while n <= laatste:
        p = re.sub(r"\s+", " ", get(c, LISTING_URL + ("" if n == 1 else f"&_paged={n}")).text)
        if n == 1:
            laatste = max([int(x) for x in re.findall(r"_paged=(\d+)", p)] or [1])
            m = re.search(r"(\d)[.,](\d) / 5[.,]0 (\d+) beoordeeld", tekst_van(re.sub(r"<(script|style).*?</\1>", " ", p)))
            if not m:
                raise SystemExit("Google-score niet gevonden op de site")
            score, reviews = f"{m[1]},{m[2]}", int(m[3])
        for k in p.split('class="supply-item supply-item--grid"')[1:]:
            if v := kaart(k):
                autos.setdefault(v["id"], v)
        n += 1
        time.sleep(HTTP_DELAY)
    if len(autos) < (laatste - 1) * 12:
        raise SystemExit(f"maar {len(autos)} auto's op {laatste} lijstpagina's: lijst niet compleet")
    return autos, score, reviews


# ---------- wordt verwacht ----------

STICKER = cv2.imread(str(A / "verwacht-sticker.png"), cv2.IMREAD_GRAYSCALE)
PLAAT = cv2.imread(str(A / "verwacht-plaat.png"), cv2.IMREAD_GRAYSCALE)
LABEL = cv2.imread(str(A / "verwacht-label.png"), cv2.IMREAD_GRAYSCALE)  # wit label rechtsboven, sinds december 2026
HOEK = cv2.imread(str(A / "verwacht-hoek.png"), cv2.IMREAD_GRAYSCALE)  # auto onder een hoes, tekst rechtsonder
HOES = cv2.imread(str(A / "verwacht-hoes.png"), cv2.IMREAD_GRAYSCALE)  # dezelfde hoesfoto zonder tekst


def verwacht(foto: bytes) -> tuple[bool, float]:
    im = cv2.imdecode(np.frombuffer(foto, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError("foto niet leesbaar")
    im = cv2.resize(im, (504, 378), interpolation=cv2.INTER_AREA)
    s = float(cv2.matchTemplate(im[0:170, 0:220], STICKER, cv2.TM_CCOEFF_NORMED).max())
    p = float(cv2.matchTemplate(im[150:290, 70:440], PLAAT, cv2.TM_CCOEFF_NORMED).max())
    b = float(cv2.matchTemplate(im[0:110, 280:504], LABEL, cv2.TM_CCOEFF_NORMED).max())
    h = float(cv2.matchTemplate(im[335:378, 330:504], HOEK, cv2.TM_CCOEFF_NORMED).max())
    # andere auto's lijken in vorm op de hoes (tot 0,82), de hoes zelf scoort 0,98 of hoger
    hoes = float(cv2.matchTemplate(cv2.resize(im, (126, 94), interpolation=cv2.INTER_AREA), HOES, cv2.TM_CCOEFF_NORMED).max())
    return max(s, p, b, h) > DREMPEL or hoes > 0.92, max(s, p, b, h)


def opdruk_bovenin(foto: bytes) -> bool:
    """Zwarte streep, los logo, schuin lint of oranje kader tegen de bovenrand: dat valt half weg tegen onze kop."""
    im = cv2.resize(cv2.imdecode(np.frombuffer(foto, np.uint8), cv2.IMREAD_COLOR), (504, 378), interpolation=cv2.INTER_AREA)
    rand = im[:14].astype(int)
    zwart = (rand.max(2) < 60).mean(1).max()
    oranje = ((rand[..., 2] > 200) & (rand[..., 0] < 90)).mean(1).max()
    return bool(max(zwart, oranje) > 0.05)


# ---------- beeld ----------

def naam(t: str) -> str:
    t = NAMEN.get(t, t)
    t = re.sub(r"^Land Rover (?=Range Rover)", "", t)
    return re.sub(r"^Mercedes-Benz", "Mercedes", t)


NAMEN = {  # schrijfwijze van de site -> schrijfwijze van het merk
    "BMW 2 Serie": "BMW 2-serie", "BMW 5 Serie": "BMW 5-serie", "Fiat 500E": "Fiat 500e", "Ford FOCUS Wagon": "Ford Focus Wagon",
    "Hyundai KONA": "Hyundai Kona", "Kia Ev6": "Kia EV6", "Kia Xceed": "Kia XCeed", "Nissan QASHQAI": "Nissan Qashqai",
    "Opel KARL": "Opel Karl", "Toyota PROACE Electric Verso": "Toyota Proace Electric Verso"}


def letter(gewicht: int, maat: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(A / f"Montserrat-{gewicht}.ttf"), maat)


@lru_cache
def vorm(pad: str) -> hb.Font:
    return hb.Font(hb.Face(hb.Blob.from_file_path(pad)))


def stappen(t: str, f) -> list[float]:
    """Breedte per teken met kerning. Pillow zelf kent zonder Raqm geen kerning en rondt af op hele pixels."""
    font = vorm(f.path)
    buf = hb.Buffer()
    buf.add_str(t)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": False})
    if len(buf.glyph_infos) != len(t) or any(g.codepoint == 0 for g in buf.glyph_infos):
        raise ValueError(f"teken ontbreekt in het lettertype: {t}")
    return [p.x_advance * f.size / font.face.upem for p in buf.glyph_positions]


def breedte(t: str, f, sp: float = 0) -> float:
    return sum(stappen(t, f)) + sp * f.size * len(t)


def zet(d, t: str, x: float, basislijn: float, f, kleur: str, sp: float = 0, rechts: bool = False) -> None:
    if rechts:
        x -= breedte(t, f, sp)
    for c, stap in zip(t, stappen(t, f)):
        d.text((x, basislijn), c, font=f, fill=kleur, anchor="ls")
        x += stap + sp * f.size


def duizend(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def zonder_rand(foto: Image.Image) -> Image.Image:
    """Foto 1 van Eurocars, ongewijzigd. Alleen bij foto's met witte opvulbalken boven en onder gaat er iets af:
    daar is hun eigen onderbalk (openingstijden, adres, keurmerk) in de bron al half afgedekt, dus die gaat er heel af."""
    foto = foto.convert("RGB")
    # per rij het deel lichte pixels: door de jpeg is de rand van de balk niet overal zuiver wit
    wit = (np.asarray(foto).min(-1) > 222).mean(1) > 0.985
    boven, onder = int(np.argmin(wit)), int(np.argmin(wit[::-1]))
    if min(boven, onder) < foto.height * 0.02 or onder > foto.height * 0.15:
        return foto
    boven = min(boven, onder + round(foto.height * 0.015))  # een witte muur onder de balk telt niet mee
    rand = round(foto.width * 0.028)
    return foto.crop((rand, boven + 1, foto.width - rand, round(foto.height * 0.83)))


def op_breedte(foto: Image.Image, breed: int) -> Image.Image:
    f = zonder_rand(foto)
    return f.resize((breed, round(f.height * breed / f.width)), Image.LANCZOS)


def vierkant(foto: Image.Image) -> Image.Image:
    """1:1: de hele foto, met wit erboven en eronder."""
    f = op_breedte(foto, 1080)
    im = Image.new("RGB", (1080, 1080), WIT)
    im.paste(f, (0, (1080 - f.height) // 2))
    return im


def staand(foto: Image.Image, model: str, prijs: int, gegevens: list[str], score: str) -> Image.Image:
    """4:5: logo en Google-score op wit, de hele foto, en een donker vlak dat in elke kaart op 950 begint."""
    S = 2  # dubbel tekenen en verkleinen: strakke letters
    W, kop, vlak = 1080 * S, 140 * S, 950 * S
    im = Image.new("RGB", (W, 1350 * S), WIT)
    d = ImageDraw.Draw(im)

    f = op_breedte(foto, W)
    if f.height > vlak - kop:  # iets hoger dan 4:3: alleen muur aan de bovenkant eraf
        f = f.crop((0, f.height - (vlak - kop), W, f.height))
    top = vlak - f.height - kop
    # eerste rij waar iets anders dan muur staat (auto of prijsblok): tot daar mag het wit in de foto overlopen
    inhoud = int(np.argmax((np.asarray(f).min(-1) < 120).any(1)))
    beeld = Image.new("RGB", (W, vlak - kop), WIT)
    if top > 0:  # lagere foto: de kleur van de muur loopt door naar boven
        muur = f.crop((0, 4, W, 24)).resize((24, 1), Image.BOX).resize((W, 1), Image.BICUBIC)
        beeld.paste(muur.resize((W, top + 4)), (0, 0))
        beeld.paste(f.crop((0, 4, W, f.height)), (0, top + 4))
    else:
        beeld.paste(f, (0, 0))
    lengte = max(1, round((top + inhoud) * 0.95))
    t = np.linspace(0, 1, lengte)
    masker = np.full((beeld.height, W), 255, np.uint8)
    masker[:lengte] = ((t * t * (3 - 2 * t)) * 255)[:, None]
    im.paste(beeld, (0, kop), Image.fromarray(masker))
    d.rectangle((0, vlak, W, 1350 * S), fill=BLAUW)

    logo = Image.open(A / "logo.png").convert("RGBA")
    logo = logo.resize((400 * S, round(400 * S * logo.height / logo.width)), Image.LANCZOS)
    im.paste(logo, (60 * S, (kop - logo.height) // 2), logo)
    tekst, vet = f"{score} op Google", letter(700, 32 * S)
    zet(d, tekst, 1020 * S, 81 * S, vet, DONKER, rechts=True)
    g = Image.open(A / "google-g.png").convert("RGBA").resize((36 * S, 36 * S), Image.LANCZOS)
    im.paste(g, (round(1020 * S - breedte(tekst, vet)) - 50 * S, 52 * S), g)

    maat = 60.0
    while breedte(model, letter(700, maat * S), -0.01) > 960 * S and maat > 30:
        maat -= 1
    zet(d, model, 60 * S, 1056 * S, letter(700, maat * S), WIT, -0.01)
    zet(d, "€ " + duizend(prijs), 60 * S, 1162 * S, letter(700, 88 * S), ORANJE, -0.02)
    zet(d, "   |   ".join(gegevens), 60 * S, 1258 * S, letter(500, 34 * S), "#C9D1D9")
    return im.resize((1080, 1350), Image.LANCZOS)


def prijsklasse(p: int) -> str:
    vorig = 0
    for g in PRIJSKLASSEN:
        if p < g:
            return f"{vorig} tot {g}" if vorig else f"tot {g}"
        vorig = g
    return f"vanaf {vorig}"


def motoren() -> dict[str, str]:
    ns = "{http://base.google.com/ns/1.0}"
    return {i.findtext(ns + "id"): i.findtext(ns + "engine") or "" for i in ET.parse(FEED_PATH).getroot().iter("item")}


def main() -> int:
    map_beeld = DOEL / "beeld"
    map_beeld.mkdir(parents=True, exist_ok=True)
    start = datetime.now(timezone.utc)
    motor = motoren()
    rijen, niet, wacht, handel, scores, nieuw = [], {}, [], [], [], 0
    with httpx.Client(timeout=HTTP_TIMEOUT, headers={"User-Agent": USER_AGENT}, follow_redirects=True) as c:
        autos, score, n_reviews = lijst(c)
        print(f"personenauto's op de site: {len(autos)}; Google {score} bij {n_reviews} reviews", flush=True)
        for i, v in autos.items():
            try:
                detail, pagina = None, None
                try:
                    foto = get(c, re.sub(r"-\d+x\d+(?=\.jpe?g$)", "", v["foto"])).content  # volle maat, niet de lijstfoto
                except (httpx.HTTPError, TypeError):  # lijstfoto bestaat niet: foto 1 van de detailpagina
                    pagina = get(c, v["url"]).text
                    detail = parse_detail(i, v["url"], v["vestiging"], pagina, [])
                    if not detail.photos:
                        niet[i] = "geen foto op de site"
                        continue
                    foto = get(c, detail.photos[0]).content
                raak, s = verwacht(foto)
                scores.append(s)
                if raak:
                    wacht.append(i)
                    continue
                if opdruk_bovenin(foto):
                    niet[i] = "opdruk tegen de bovenrand van foto 1"
                    continue
                pagina = pagina or get(c, v["url"]).text
                if HANDEL.search(tekst_van(pagina)):
                    handel.append(i)
                    continue
                if i not in motor:  # staat niet in de Google-feed (bijvoorbeeld marge-auto's)
                    detail = detail or parse_detail(i, v["url"], v["vestiging"], pagina, [])
                    detail.trim = v["type"]
                    motor[i] = engine(detail) or ""
                brandstof = BRANDSTOF.get(motor[i])
                mist = [k for k in ("naam", "prijs", "km", "jaar", "bak") if not v[k] and v[k] != 0] + ([] if brandstof else ["brandstof"])
                if mist:
                    niet[i] = "mist " + ", ".join(mist)
                    continue
                model = naam(v["naam"])
                gegevens = [v["jaar"], f"{duizend(v['km'])} km", brandstof, v["bak"]]
                sleutel = "|".join((ONTWERP, model, str(v["prijs"]), *gegevens, score, hashlib.sha1(foto).hexdigest()))
                naam_1 = f"{i}-{hashlib.sha1(sleutel.encode()).hexdigest()[:8]}"
                if not all((map_beeld / f"{naam_1}{k}.jpg").exists() for k in ("", "-45")):
                    bron = Image.open(io.BytesIO(foto))
                    vierkant(bron).save(map_beeld / f"{naam_1}.jpg", quality=86, optimize=True)
                    staand(bron, model, v["prijs"], gegevens, score).save(map_beeld / f"{naam_1}-45.jpg", quality=86, optimize=True)
                    nieuw += 1
            except Exception as e:  # noqa: BLE001
                niet[i] = f"{type(e).__name__}: {e}"
                continue
            finally:
                time.sleep(HTTP_DELAY / 4)
            rijen.append({
                "id": i, "title": model,
                "description": f"{model} {v['type']}. Bouwjaar {v['jaar']}, {duizend(v['km'])} km, {brandstof.lower()}, {v['bak'].lower()}. "
                               f"Te bekijken bij Eurocars in {v['vestiging']}.",
                "availability": "in stock", "condition": "used", "price": f"{v['prijs']}.00 EUR",
                "link": f"{v['url']}?{v['query']}", "image_link": f"{PUBLIC_BASE_URL}/meta/beeld/{naam_1}.jpg",
                "image[0].url": f"{PUBLIC_BASE_URL}/meta/beeld/{naam_1}.jpg", "image[0].tag[0]": "vierkant",
                "image[1].url": f"{PUBLIC_BASE_URL}/meta/beeld/{naam_1}-45.jpg", "image[1].tag[0]": "ASPECT_RATIO_4_5_PREFERRED",
                "brand": v["naam"].split(" ")[0] if not v["naam"].startswith(("Land Rover", "Alfa Romeo", "Lynk & Co")) else
                         next(b for b in ("Land Rover", "Alfa Romeo", "Lynk & Co") if v["naam"].startswith(b)),
                "google_product_category": "916", "product_type": "Occasion > Personenauto",
                "custom_label_0": v["vestiging"], "custom_label_1": brandstof, "custom_label_2": prijsklasse(v["prijs"]),
                "custom_label_3": "", "custom_label_4": v["bak"]})
    # per model de goedkoopste markeren: productset zonder dubbele modellen in de carrousel
    for r in {r["title"]: r for r in sorted(rijen, key=lambda r: -float(r["price"].split()[0]))}.values():
        r["custom_label_3"] = "goedkoopste van model"
    beschikbaar = len(autos) - len(wacht) - len(handel)
    if not wacht:
        raise SystemExit("geen enkele auto 'wordt verwacht' herkend: waarschijnlijk is de sticker veranderd, feed niet overschreven")
    if len(rijen) < beschikbaar * MIN_DEEL:
        raise SystemExit(f"maar {len(rijen)} van {beschikbaar} beschikbare auto's: feed niet overschreven. {niet}")

    pad = DOEL / "feed.csv"
    oud = set(re.findall(r"/beeld/([^,\s\"]+)", pad.read_text(encoding="utf-8"))) if pad.exists() else set()
    tmp = pad.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rijen[0]))
        w.writeheader()
        w.writerows(sorted(rijen, key=lambda r: r["id"]))
    tmp.replace(pad)
    # beelden uit de vorige feed blijven één ronde staan: Meta kan ze nog ophalen
    houden = oud | {r[k].rsplit("/", 1)[1] for r in rijen for k in ("image_link", "image[1].url")}
    for p in map_beeld.glob("*.jpg"):
        if p.name not in houden:
            p.unlink()
    onder = [s for s in scores if s <= DREMPEL]
    status = {"ok": True, "site": len(autos), "verwacht": len(wacht), "handel_export": len(handel), "beschikbaar": beschikbaar, "in_feed": len(rijen),
              "hoogste_score_beschikbaar": round(max(onder, default=0), 3),
              "laagste_score_verwacht": round(min(s for s in scores if s > DREMPEL), 3),
              "prijsklassen": dict(Counter(r["custom_label_2"] for r in rijen)), "nieuwe_beelden": nieuw,
              "niet_in_feed": niet, "verwacht_ids": sorted(wacht), "handel_ids": sorted(handel),
              "started_at": start.isoformat(), "finished_at": datetime.now(timezone.utc).isoformat()}
    (DOEL / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: x for k, x in status.items() if k not in ("verwacht_ids",)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
