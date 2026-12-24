"""把冻结后的第三版在 613 道数控开发题上的结果写入 cnc.json。需要项目源码和手册索引。

    PYTHONHASHSEED=0 python -B record_cnc.py
"""
import json
import sys

import tune

sys.path.insert(0, str(tune.HERE.parent))


def main():
    runs = tune.replay((["equal", "frozen"], True))
    (before, old), (after, new) = runs["equal"], runs["frozen"]
    positive = [k for k in old if old[k]["positive"]]
    report = {"before": before, "after": after}
    for name in ("top5", "kept"):
        report[f"{name}_lost"] = [k for k in positive if old[k][name] and not new[k][name]]
    report["refusal_lost"] = [k for k in old if not old[k]["positive"] and old[k]["refused"] and not new[k]["refused"]]
    report["first_target_up"] = sum(new[k]["mrr"] > old[k]["mrr"] for k in positive)
    report["first_target_down"] = sum(new[k]["mrr"] < old[k]["mrr"] for k in positive)
    report["passed"] = tune.passes(after)
    (tune.HERE / "cnc.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
