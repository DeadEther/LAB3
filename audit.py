"""Независимая проверка ответа аудитора по данным coverage.py."""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def audit(threshold=80):
    if not 0 <= threshold <= 100:
        raise ValueError("Порог должен быть от 0 до 100")
    report = ET.parse("coverage.xml").getroot()
    total = int(report.attrib["lines-valid"])
    covered = int(report.attrib["lines-covered"])
    if total == 0:
        raise ValueError("XML не содержит строк для анализа")
    missing, branches = [], []
    for file in report.iter("class"):
        name = file.attrib["filename"]
        for line in file.findall("lines/line"):
            location = name + ":" + line.attrib["number"]
            if int(line.attrib["hits"]) == 0:
                missing.append(location)
            for target in line.get("missing-branches", "").split(","):
                if target:
                    branches.append(location + "->" + target)
    ok = 100 * covered >= threshold * total
    return dict(status="PASS" if ok else "FAIL", coverage=round(100*covered/total, 2),
                threshold=threshold, lines=[covered, total],
                branches=[int(report.attrib[k]) for k in ("branches-covered", "branches-valid")],
                uncovered=missing, missing_branches=branches,
                recommendation="" if ok else "Добавить проверки для " + ", ".join(missing))


if __name__ == "__main__":
    result = audit(float(sys.argv[1]) if len(sys.argv)>1 else 80)
    path = Path("pipeline_result.json")
    if "--verify" in sys.argv:
        answer = json.loads(path.read_text())
        for field in ("status", "threshold", "coverage", "uncovered", "missing_branches"):
            if answer[field] != result[field]:
                sys.exit("Расхождение с XML: " + field)
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(path.read_text())
    sys.exit(0 if result["status"] == "PASS" else 2)
