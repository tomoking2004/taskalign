"""論文の原稿（LaTeX）の，確定前の走査のうち機械で数えられる項を数える．

    python -X utf8 scan.py <原稿のフォルダ> [--main 親.tex] [--pdf 原稿.pdf] [--exclude 名 ...]

scan.md の 1〜6 に当たる．出力は項の番号ごとの件数と当たりの場所で，判断はしない．
4（手動空白）は当たりを並べるだけなので，例外（typesetting.md の §1）かは読む側が見る．
7・8 の材料として，--pdf を渡すと，ページ数・用紙・暗号化・大きさも出す．
標準ライブラリだけで動く．pdffonts・pdfinfo が PATH に無ければ，その項を「未実行」と出す．

終了コード：1〜3・5・6 に違反が無ければ 0，在れば 1，引数の誤りは 2．
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

CHARS = r"[、。]|[０-９Ａ-Ｚａ-ｚ]|[ｦ-ﾟ]|〜"
SPACING = r"\\vspace|\\hspace"
SPACING_FIXED = r"〒\hspace{0pt}"  # 公式サンプル由来の定型（typesetting.md の §1 の例外）
LABEL = r"\\label\{"
LABEL_LOOSE = r"\\label\{(?!(chap|sec|tab|fig|eq):)"
LOG = (("エラー", r"^!"), ("Warning", r"Warning"), ("Overfull", r"Overfull"),
       ("Underfull", r"Underfull"), ("undefined", r"undefined"))
COMMENT = re.compile(r"(?<!\\)%.*")
MAX_SHOWN = 20  # 一つの項で並べる当たりの上限


def sources(folder: Path, exclude: list[str]) -> list[Path]:
    """走査する *.tex．除く名のフォルダの下は見ない．"""
    return sorted(
        p for p in folder.rglob("*.tex")
        if not any(part in exclude for part in p.relative_to(folder).parts[:-1])
    )


def hits(files: list[Path], folder: Path, pattern: str, strip: str = "") -> list[str]:
    """パターンに当たる行を「ファイル:行」で返す．"""
    found = []
    for path in files:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(pattern, line.replace(strip, "") if strip else line):
                found.append(f"{path.relative_to(folder).as_posix()}:{i}")
    return found


def expand(path: Path, seen: set[Path]) -> str:
    """親のファイルから \\input・\\include を順に開き，注釈を除いた本文を返す．"""
    if path in seen or not path.exists():
        return ""
    seen.add(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(COMMENT.sub("", line) for line in lines)

    def child(m: re.Match[str]) -> str:
        name = m.group(1).strip()
        return expand(path.parent / (name if name.endswith(".tex") else name + ".tex"), seen)

    return re.sub(r"\\(?:input|include)\{([^}]*)\}", child, text)


def find_main(files: list[Path]) -> Path | None:
    """\\documentclass を持つファイルが一つなら，それを親とする．"""
    mains = [p for p in files
             if re.search(r"^[^%]*\\documentclass", p.read_text(encoding="utf-8"), re.MULTILINE)]
    return mains[0] if len(mains) == 1 else None


def tool(name: str, *args: str) -> str | None:
    """外の道具を走らせて出力を返す．PATH に無ければ None．"""
    if shutil.which(name) is None:
        return None
    done = subprocess.run([name, *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False)
    return done.stdout


def show(title: str, found: list[str]) -> None:
    more = f" ほか {len(found) - MAX_SHOWN} 件" if len(found) > MAX_SHOWN else ""
    where = f"（{' '.join(found[:MAX_SHOWN])}{more}）" if found else ""
    print(f"{title}：{len(found)} 件{where}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(
        description="論文の原稿の，確定前の走査（scan.md の 1〜6）を数える．")
    ap.add_argument("folder", type=Path, help="原稿のフォルダ")
    ap.add_argument("--main", type=Path,
                    help="親の tex（既定：\\documentclass を持つ唯一のファイル）")
    ap.add_argument("--pdf", type=Path, help="組んだ PDF（2 と，7・8 の材料を出す）")
    ap.add_argument("--exclude", nargs="*", default=["template"],
                    help="走査から除くフォルダの名（既定：template）")
    args = ap.parse_args()
    if not args.folder.is_dir():
        print(f"フォルダが無い：{args.folder}", file=sys.stderr)
        return 2
    files = sources(args.folder, args.exclude)
    if not files:
        print(f"*.tex が無い：{args.folder}", file=sys.stderr)
        return 2
    main_tex = args.main or find_main(files)
    if main_tex is None or not main_tex.exists():
        print("親の tex が一つに決まらない．--main で指す", file=sys.stderr)
        return 2
    bad = 0

    # 1. コンパイルのログ（親の tex と同じ名の .log）
    log = main_tex.with_suffix(".log")
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        counts = {name: sum(bool(re.search(p, line)) for line in lines) for name, p in LOG}
        bad += sum(counts.values())
        print(f"1 ログ（{log.name}）：" + "，".join(f"{k} {v}" for k, v in counts.items()))
    else:
        print(f"1 ログ：未実行（{log.name} が無い．組んでから走らせる）")

    # 2. フォント埋め込み（と，7・8 の材料）
    if args.pdf is None:
        print("2 フォント埋め込み：未実行（--pdf が無い）")
    elif not args.pdf.exists():
        print(f"PDF が無い：{args.pdf}", file=sys.stderr)
        return 2
    else:
        fonts = tool("pdffonts", str(args.pdf))
        if fonts is None:
            print("2 フォント埋め込み：未実行（pdffonts が PATH に無い）")
        else:
            rows = [r.split() for r in fonts.splitlines()[2:] if r.strip()]
            loose = [r[0] for r in rows if r[-5] != "yes"]
            bad += len(loose)
            show(f"2 埋め込まれていないフォント（全 {len(rows)} 書体）", loose)
        info = tool("pdfinfo", str(args.pdf))
        if info is None:
            print("  PDF の材料：未実行（pdfinfo が PATH に無い）")
        else:
            got = {k: m.group(1).strip() if (m := re.search(rf"^{k}:\s+(.*)$", info, re.MULTILINE))
                   else "?" for k in ("Pages", "Page size", "Encrypted")}
            print(f"  PDF の材料：ページ {got['Pages']}，用紙 {got['Page size']}，"
                  f"暗号化 {got['Encrypted']}，大きさ {args.pdf.stat().st_size} バイト")

    # 3〜5. 文字・手動空白・ラベル規約
    found = hits(files, args.folder, CHARS)
    bad += len(found)
    show("3 文字（、。 全角英数 半角カナ 〜）", found)
    show("4 手動空白（定型の 〒\\hspace{0pt} を除く．例外かを見る）",
         hits(files, args.folder, SPACING, SPACING_FIXED))
    loose = hits(files, args.folder, LABEL_LOOSE)
    bad += len(loose)
    labelled = len(hits(files, args.folder, LABEL))
    show(f"5 接頭辞が規約外のラベル（\\label のある行 {labelled}）", loose)

    # 6. 文献の並び（本文初出順と \bibitem の順）
    body = expand(main_tex, set())
    cited = re.findall(r"\\cite(?:\[[^\]]*\])*\{([^}]*)\}", body)
    cites = list(dict.fromkeys(k.strip() for keys in cited for k in keys.split(",")))
    bibs = re.findall(r"\\bibitem\{([^}]*)\}", body)
    if cites == bibs:
        print(f"6 文献の並び：一致（{len(bibs)} 本）")
    else:
        bad += 1
        first = next((i for i, (c, b) in enumerate(zip(cites, bibs), 1) if c != b),
                     min(len(cites), len(bibs)) + 1)
        print(f"6 文献の並び：不一致（初出 {len(cites)} 本，\\bibitem {len(bibs)} 本，"
              f"{first} 番目から違う．引かれない文献 {sorted(set(bibs) - set(cites))}，"
              f"文献の無い引用 {sorted(set(cites) - set(bibs))}）")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
