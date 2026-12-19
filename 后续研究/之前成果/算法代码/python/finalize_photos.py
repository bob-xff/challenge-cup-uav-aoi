# -*- coding: utf-8 -*-
"""收尾：剔除混入的「非街景」照片、规范文件名、同步 CSV 与说明文档。"""
import csv
import io
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "路口实景图片")
CSV = os.path.join(OUT, "图片索引.csv")
MD = os.path.join(OUT, "图片清单与来源说明.md")
GROUND = os.path.join(OUT, "02_地面照片_WikimediaCommons")
EXCLUDED = os.path.join(OUT, "_已排除_非街景照片")

STRONG = ["road", "street", "avenue", "intersection", "junction", "boulevard",
          "highway", "crossing", "pavement", "sidewalk", "traffic",
          "路", "街", "大道", "路口", "交叉口", "立交", "天桥", "人行道", "交通"]
REJECT = ["路灯", "标语", "mailbox", "atm", "bus stop", "tvm", "铭牌", "plaque",
          "concourse", "instrument", "price tag", "arcade", "logo", "map",
          "diagram", "chart", "schematic", "线路图", "示意", "徽", "旗帜",
          "service centre", "stairs", "体育馆", "stadium", "theater"]


def qualified(title):
    t = title.lower()
    if any(w in t for w in REJECT):
        return False
    return any(w in t for w in STRONG)


def main():
    rows = list(csv.DictReader(io.open(CSV, encoding="utf-8-sig")))
    keep, moved, renamed = [], 0, 0
    os.makedirs(EXCLUDED, exist_ok=True)

    for r in rows:
        if not r["kind"].startswith("地面"):
            keep.append(r)
            continue
        title = r["source"].replace("Wikimedia Commons: ", "")
        p = os.path.join(OUT, r["file"].replace("/", os.sep))
        if not qualified(title):
            if os.path.exists(p):
                dst = os.path.join(EXCLUDED, os.path.basename(p))
                os.replace(p, dst)
                moved += 1
                print("  排除:", os.path.basename(p)[:72], flush=True)
            continue
        # 规范 .jpg.jpg 之类的双后缀
        base = os.path.basename(p)
        clean = re.sub(r"\.jpe?g\.jpg$", ".jpg", base, flags=re.I)
        clean = re.sub(r"\.png\.jpg$", ".jpg", clean, flags=re.I)
        if clean != base:
            np = os.path.join(os.path.dirname(p), clean)
            if os.path.exists(p):
                os.replace(p, np)
            r["file"] = os.path.relpath(np, OUT).replace("\\", "/")
            renamed += 1
        keep.append(r)

    with io.open(CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(keep)

    # 同步说明文档里的数字，并补一段排除说明
    md = io.open(MD, encoding="utf-8").read()
    n_ground = sum(1 for r in keep if r["kind"].startswith("地面"))
    combos = len({r["scene"] + "@" + r["point"] for r in keep
                  if r["kind"].startswith("地面")})
    md = re.sub(r"\| 仅 \d+ 个点位组合有货 \|",
                "| %d 张 / %d 个点位组合有货 |" % (n_ground, combos), md)
    anchor = ("因此**没有**「站在路口拍的街景照」，周边照片只能作为城市环境的参照，不能当作该路口的证据图。")
    extra = (anchor + "\n\n"
             "> **已做的清洗**：Commons 的地理检索会把「银行 ATM」「邮筒」「路灯标语」「公交站牌」也算作附近照片，"
             "本批只保留**照片标题中含明确道路／街道名**的，其余移到 `_已排除_非街景照片/`，未删除、不进索引。"
             "即便保留下来的，也只是该路口周边数百米内的街区照片，**不是**路口本身的视角。")
    md = md.replace(anchor, extra)
    io.open(MD, "w", encoding="utf-8", newline="\n").write(md)

    # 预览图改成正式名字
    prev = os.path.join(OUT, "_预览_坐标对齐检查.png")
    if os.path.exists(prev):
        os.replace(prev, os.path.join(OUT, "00_坐标对齐验证.png"))

    print("=" * 60, flush=True)
    print("索引保留 %d 行（原 %d）；排除 %d 张；规范文件名 %d 个"
          % (len(keep), len(rows), moved, renamed), flush=True)
    print("合格地面照片 %d 张，覆盖 %d 个点位组合" % (n_ground, combos), flush=True)


if __name__ == "__main__":
    main()
