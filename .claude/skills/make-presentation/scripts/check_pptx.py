"""pptx の部品・文字・色を検査する．標準ライブラリだけで動く．

    python -X utf8 check_pptx.py 資料.pptx          部品・メモ・文字の指摘と，使われた値を出す
    python -X utf8 check_pptx.py --contrast 4A8C45 FFFFFF   文字と背景のコントラスト
    python -X utf8 check_pptx.py --delta-e A6A6A6 4A8C45    色差（通常の色覚，色覚の模擬の最小）

scan.md の 2（部品の検証）・5（メモが空）と，4（文字の走査）のうち機械で数えられるものに当たる．
10 については，使われている色・字の大きさ・書体を数えて出すので，決めた値のほかが無いかを見る．
用語の揺れ・送り仮名，グラフの中の文字，寸法・収まり・見た目は見ない．画像に書き出して確かめる．
python-pptx・Open XML SDK・PowerPoint で開けるかも見ない（scan.md の 2 の残り）．

終了コード：指摘が無ければ 0，在れば 1，引数の誤りは 2．
"""

from __future__ import annotations

import argparse
import posixpath
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
EMU_PER_CM = 360000


def check_parts(path: str) -> tuple[list[str], dict[str, ET.Element]]:
    """部品の検証．指摘と，開けた XML を返す．"""
    found = []
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    xml = {}
    for n, b in parts.items():
        if n.endswith((".xml", ".rels")):
            try:
                xml[n] = ET.fromstring(b)
            except ET.ParseError as e:
                found.append(f"{n}：整形式でない（{e}）")
    if "[Content_Types].xml" not in xml:
        return [*found, "[Content_Types].xml が無いか，開けない"], xml
    types = xml["[Content_Types].xml"]
    named = {e.get("PartName").lstrip("/") for e in types if e.tag.endswith("Override")}
    default = {e.get("Extension").lower() for e in types if e.tag.endswith("Default")}
    found += [f"{n}：宣言だけが残る" for n in sorted(named - parts.keys())]
    found += [f"{n}：型の宣言が無い" for n in parts
              if n != "[Content_Types].xml" and n not in named
              and n.rsplit(".", 1)[-1].lower() not in default]
    used = set()
    for n, root in xml.items():
        if not n.endswith(".rels"):
            continue
        folder, file = posixpath.split(n)
        source = posixpath.join(posixpath.dirname(folder), file[:-5])
        ids = set()
        for e in root:
            ids.add(e.get("Id"))
            if e.get("TargetMode") == "External":
                continue
            t = e.get("Target")
            t = (t.lstrip("/") if t.startswith("/")
                 else posixpath.normpath(posixpath.join(posixpath.dirname(source), t)))
            used.add(t)
            if t not in parts:
                found.append(f"{n}：指す部品が無い（{t}）")
        if source in xml:
            asked = {v for e in xml[source].iter() for k, v in e.attrib.items()
                     if k.startswith(R) and v}
            found += [f"{source}：関係が無い（{i}）" for i in sorted(asked - ids)]
    found += [f"{n}：どこからも参照されない" for n in parts
              if not n.endswith(".rels") and n != "[Content_Types].xml" and n not in used]
    for n, root in xml.items():
        ids = [e.get("id") for e in root.iter() if e.tag.endswith("}cNvPr")]
        if n.startswith("ppt/slides/") and len(ids) != len(set(ids)):
            found.append(f"{n}：図形の id が重なる")
        for e in root.iter():
            if (e.tag in (A + "rPr", A + "defRPr", A + "endParaRPr")
                    and len(e.findall(A + "latin")) > 1):
                found.append(f"{n}：一つの文字指定に latin が二つ")
            if e.tag.endswith(("}axId", "}crossAx")) and (e.get("val") or "0").startswith("-"):
                found.append(f"{n}：軸の id が負")
        if n.startswith("ppt/notesSlides/") and "".join(
                t.text or "" for t in root.iter(A + "t")).strip("0123456789 \n"):
            found.append(f"{n}：メモに文字がある")
    app = parts.get("docProps/app.xml", b"").decode("utf-8")
    slides = sum(bool(re.fullmatch(r"ppt/slides/slide\d+\.xml", n)) for n in parts)
    if (m := re.search(r"<Slides>(\d+)</Slides>", app)) and int(m[1]) != slides:
        found.append("app.xml：枚数が違う")
    if m := re.search(r'<TitlesOfParts>.*?size="(\d+)".*?</TitlesOfParts>', app, re.DOTALL):
        if int(m[1]) != m[0].count("<vt:lpstr>"):
            found.append("app.xml：TitlesOfParts の size と要素数が違う")
        pairs = re.search(r"<HeadingPairs>.*?</HeadingPairs>", app, re.DOTALL)
        if pairs and sum(map(int, re.findall(r"<vt:i4>(\d+)</vt:i4>", pairs[0]))) != int(m[1]):
            found.append("app.xml：HeadingPairs の数の和が size と違う")
    return found, xml


# 句読点を「，．」に揃える資料のための規則．数の後の単位と和文の間は，空白の欠けに数えない
UNITS = ("pt", "px", "dpi", "cm", "mm", "km", "nm", "in", "kg", "mg", "ms",
         "GB", "MB", "KB", "TB", "Hz", "m", "g", "s", "h")
UNIT = "".join(rf"(?<!\d{u})" for u in UNITS)
JA = "[ぁ-ゖァ-ヺー々一-鿿]"
CHARS = {
    "、。": "[、。]", "全角英数": "[０-９Ａ-Ｚａ-ｚ]", "半角カナ": "[ｦ-ﾟ]",
    "全角記号": "[＝＋＜＞％]", "波ダッシュ": "[〜～]", "ハイフンの負号": r"(?<![A-Za-z0-9])-\d",
    "和欧の空白": rf"(?<=[A-Za-zΑ-Ωα-ω]){UNIT}(?={JA})|(?<={JA})(?=[A-Za-zΑ-Ωα-ω])",
}


def check_chars(xml: dict[str, ET.Element]) -> list[str]:
    """スライドの段落ごとに，表記の規則に当たる文字を探す．"""
    found = []
    for n, root in xml.items():
        if not n.startswith("ppt/slides/slide"):
            continue
        for p in root.iter(A + "p"):
            text = "".join("\n" if e.tag == A + "br" else e.text or ""
                           for e in p.iter() if e.tag in (A + "t", A + "br"))
            found += [f"{n}：{name}：{text}" for name, pattern in CHARS.items()
                      if re.search(pattern, text)]
    return found


def used_values(xml: dict[str, ET.Element]) -> dict[str, dict[str, int]]:
    """スライドとグラフで使われた色・字の大きさ・書体を数える．"""
    seen: dict[str, dict[str, int]] = {"色": {}, "字の大きさ": {}, "書体": {}}
    for n, root in xml.items():
        if not n.startswith(("ppt/slides/slide", "ppt/charts/chart")):
            continue
        for e in root.iter():
            key, v = {A + "srgbClr": ("色", e.get("val")), A + "latin": ("書体", e.get("typeface")),
                      A + "ea": ("書体", e.get("typeface")),
                      A + "rPr": ("字の大きさ", e.get("sz"))}.get(e.tag, (None, None))
            if v:
                seen[key][v] = seen[key].get(v, 0) + 1
    return seen


def _linear(h: str) -> list[float]:
    v = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in v]


def contrast(a: str, b: str) -> float:
    """WCAG 2 の輝度の比．"""
    lo, hi = sorted(0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05 for r, g, b in map(_linear, (a, b)))
    return hi / lo


_CVD = (  # 色覚の模擬の行列（1型，2型，3型）
    ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216),
     (-0.003882, -0.048116, 1.051998)),
    ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413),
     (-0.011820, 0.042940, 0.968881)),
    ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602),
     (0.004733, 0.691367, 0.303900)),
)


def _oklab(r: float, g: float, b: float) -> tuple[float, float, float]:
    l, m, s = (max(x, 0) ** (1 / 3) for x in (
        0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
        0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
        0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def delta_e(a: str, b: str) -> tuple[float, float]:
    """OKLab の色差（×100）．通常の色覚での値と，色覚の模擬三つでの最小を返す．"""
    p, q = _linear(a), _linear(b)

    def d(x: list[float], y: list[float]) -> float:
        return 100 * sum((u - v) ** 2 for u, v in zip(_oklab(*x), _oklab(*y))) ** 0.5

    def sim(c: list[float], m: tuple) -> list[float]:
        return [min(1, max(0, sum(u * v for u, v in zip(row, c)))) for row in m]

    return d(p, q), min(d(sim(p, m), sim(q, m)) for m in _CVD)


def _hex(value: str) -> str:
    value = value.lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", value):
        raise argparse.ArgumentTypeError(f"色は 16 進 6 桁で書く：{value}")
    return value


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="pptx の部品・メモ・文字を検査し，使われた色・字の大きさ・書体を数える．")
    ap.add_argument("pptx", nargs="?", help="検査する pptx")
    ap.add_argument("--contrast", nargs=2, type=_hex, metavar=("字", "地"),
                    help="二色のコントラスト（WCAG 2）を出す")
    ap.add_argument("--delta-e", nargs=2, type=_hex, metavar=("色1", "色2"),
                    help="二色の色差（通常の色覚，色覚の模擬の最小）を出す")
    args = ap.parse_args()
    if args.contrast:
        print(f"コントラスト {contrast(*args.contrast):.2f}:1")
    if args.delta_e:
        normal, cvd = delta_e(*args.delta_e)
        print(f"色差 通常 {normal:.1f}，色覚の模擬の最小 {cvd:.1f}")
    if args.pptx is None:
        if args.contrast or args.delta_e:
            return 0
        ap.error("pptx か，--contrast・--delta-e のどれかを渡す")
    try:
        problems, xml = check_parts(args.pptx)
    except (OSError, zipfile.BadZipFile) as e:
        print(f"開けない：{args.pptx}（{e}）", file=sys.stderr)
        return 2
    problems += check_chars(xml)
    print("\n".join(problems) or "指摘なし")
    size = xml.get("ppt/presentation.xml")
    size = size.find(P + "sldSz") if size is not None else None
    if size is not None:
        width, height = (int(size.get(k)) / EMU_PER_CM for k in ("cx", "cy"))
        print(f"用紙：{width:.2f} × {height:.2f} cm")
    for kind, seen in used_values(xml).items():
        print(f"{kind}：" + "，".join(f"{v}×{n}" for v, n in sorted(seen.items())))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
