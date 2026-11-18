# -*- coding: utf-8 -*-
"""根据外部 AI 盲测抽查并经人工规则核实，原地修正 11 条铁定错标样本（纯标准库零依赖）。"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = PROJECT_ROOT / "data" / "temporal_clean"

# (unique text snippet, old_label, new_label, reason)
VERIFIED_FIXES = [
    ("禁止采用破坏野生动物资源和危害人畜安全的狩猎工具和方法", "W", "R", "AUD_004: 核心为禁止破坏性狩猎工具红线"),
    ("人民警察必须遵守规定的纪律。对违反纪律和失职的人员", "R", "W", "AUD_008: 执法与纪律处分授权归W(准则2)"),
    ("国有企业管理人员在政务处分期内，不得晋升职务", "R", "W", "AUD_026: 政务处分法定后果与处分职权归W(准则2)"),
    ("高小毕业生报考初级中学和初级师范学校", "R", "N", "AUD_029: 考生报考个人义务与手续归N(准则3)"),
    ("申请配股的上市公司因存在上述（二）、（三）、（五）项规定的情形", "N", "R", "AUD_050: 不得在一年内再次提出配股申请归R"),
    ("各地的进境口岸免税商店和各经济特区试办的外币免税商店，自１９９５年１月１日起停止进口免税商品", "N", "R", "AUD_064: 停止进口免税商品禁令归R"),
    ("加收利息的具体办法由人民银行总行另行制定", "W", "N", "AUD_078: 仅规定实施日期及另行制定办法归N"),
    ("监察部自设立以来，在维护国家纪律、监督国家行政机关工作人员方面做了许多工作", "R", "N", "AUD_079: 撤销机构建议与请示非禁令归N"),
    ("国务院办公厅关于宁夏回族自治区人民政府提高中小学学杂费收费标准问题的复函", "N", "W", "AUD_099: 国办批复原则同意并要求降低幅度归W"),
    ("本办法由中央燃料工业部呈请政务院财政经济委员会批准后公布施行", "W", "N", "AUD_108: 办法施行程序性条款归N"),
    ("过去中央和省、自治区有关革命残废军人学校、教养院的各项经费开支标准的规定，一律废止", "R", "N", "AUD_109: 旧规定废止程序性条款归N"),
]


def main() -> int:
    fixed_cnt = 0
    for jp in sorted(CLEAN_DIR.glob("*.jsonl")):
        with jp.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        changed = False
        for r in rows:
            txt_norm = re.sub(r"\s+", "", r.get("text", ""))
            for snip, old_lb, new_lb, reason in VERIFIED_FIXES:
                if re.sub(r"\s+", "", snip) in txt_norm and r.get("label") == old_lb:
                    r["orig_before_audit_fix"] = old_lb
                    r["label"] = new_lb
                    r["label_source"] = "human_adjudicated"
                    r["sample_weight"] = 0.95
                    r["audit_fix_reason"] = reason
                    changed = True
                    fixed_cnt += 1
                    print(f"[FIX] {jp.name}: {old_lb} -> {new_lb} | {reason}")

        if changed:
            with jp.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            # Sync manifest.csv
            mpath = CLEAN_DIR / f"{jp.stem}_manifest.csv"
            if mpath.is_file():
                with mpath.open("r", encoding="utf-8-sig") as f:
                    mrows = list(csv.DictReader(f))
                for mr, rr in zip(mrows, rows):
                    if "label" in mr:
                        mr["label"] = rr["label"]
                    if "label_source" in mr:
                        mr["label_source"] = rr["label_source"]
                    if "sample_weight" in mr:
                        mr["sample_weight"] = rr["sample_weight"]
                if mrows:
                    with mpath.open("w", encoding="utf-8-sig", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(mrows[0].keys()))
                        w.writeheader()
                        w.writerows(mrows)

    print(f"[修正完成] 共原地修复 {fixed_cnt} 条错标样本")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
