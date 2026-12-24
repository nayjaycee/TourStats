import pickle, sys, time
import pandas as pd
from Scripts.oad2027.project import Projector
from Scripts.oad2027.engine import build_backtest_season
from Scripts.oad2027.events import WINDOWS_2026
from Scripts.oad2027.common import OUT_DIR

m = pickle.load(open(OUT_DIR / "skill_model.pkl", "rb"))
res = pd.read_parquet(OUT_DIR / "results_cache.parquet")
pj = Projector(m, res)
pj.fit_participation()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
wf = "--wf" in sys.argv   # walk-forward test setup: real 2026 league windows, saved with _wf suffix
for Y in [int(a) for a in args] or [2024, 2025, 2026]:
    t = time.time()
    print("season", Y)
    tag = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag=")), "_wf" if wf else "")
    build_backtest_season(pj, res, Y, windows=WINDOWS_2026 if wf else None, tag=tag)
    print("  done in", round(time.time() - t), "s")
