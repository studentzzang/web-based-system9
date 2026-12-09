import re, shutil
from pathlib import Path
dst = Path("classifier_runs"); dst.mkdir(exist_ok=True)
pat = re.compile(r"^\d{8}-\d{6}_")
n = 0
for src in [Path("runs"), Path("runs/classifier_runs")]:
    if not src.is_dir():
        continue
    for d in list(src.iterdir()):
        if d.is_dir() and pat.match(d.name):
            shutil.move(str(d), str(dst / d.name)); n += 1
    for f in ["README.md", "summary.csv"]:
        if (src / f).exists() and not (dst / f).exists():
            shutil.move(str(src / f), str(dst / f))
old = Path("runs/classifier_runs")
if old.is_dir() and not any(old.iterdir()):
    old.rmdir()
print("이번에 옮긴 폴더:", n, "/ classifier_runs 안 실험 수:", len(list(dst.glob("*/test_metrics.json"))))
p = Path("analysis/summary_runs.py"); s = p.read_text(encoding="utf-8-sig")
s = s.replace('ROOT / "runs" / "classifier_runs" / "classifier_runs"', 'ROOT / "classifier_runs"')
s = s.replace('ROOT / "runs" / "classifier_runs"', 'ROOT / "classifier_runs"').replace('ROOT / "runs"', 'ROOT / "classifier_runs"')
p.write_text(s, encoding="utf-8"); print("summary_runs 경로 수정 완료")
w = Path("configs/web.yaml")
if w.exists():
    t = w.read_text(encoding="utf-8-sig")
    t = t.replace("runs/classifier_runs/", "classifier_runs/").replace("model_path: runs/", "model_path: classifier_runs/")
    w.write_text(t, encoding="utf-8")
    print([l for l in t.splitlines() if l.startswith("model_path")])
