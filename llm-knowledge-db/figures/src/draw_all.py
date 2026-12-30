"""Draw every figure in both languages (English -> llm-knowledge-db/figures/, Chinese ->
llm-knowledge-db-zh-CN/figures/), then test the labels. Needs numpy, scipy, shapely and Playwright's Chromium.

  python3 draw_all.py [OUTDIR]     OUTDIR: where to put PNG previews (default: no previews, no label test)
"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["kv_cache", "delta_rule", "attention_patterns", "chinchilla", "pipeline_bubble", "zero_memory", "fp4_blocks",
         "rl_memory", "clipping", "metr_horizon", "tiered_release", "training_signal", "speculative"]


def draw(job):
    name, lang = job
    r = subprocess.run([sys.executable, str(HERE / f"{name}.py"), lang], capture_output=True, text=True)
    return name, lang, r


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as ex:
        failed = [(n, l, r.stderr) for n, l, r in ex.map(draw, [(n, l) for n in NAMES for l in ("en", "zh")]) if r.returncode]
    for n, l, err in failed:
        print(f"FAILED {n} {l}\n{err}")
    if failed:
        raise SystemExit(1)
    print(f"drew {len(NAMES)} figures in 2 languages")
    if len(sys.argv) > 1:
        svgs = [str(d / f"{n}.svg") for d in (HERE.parent, HERE.parents[2] / "llm-knowledge-db-zh-CN" / "figures") for n in NAMES]
        subprocess.run([sys.executable, str(HERE / "kit" / "look.py"), sys.argv[1], *svgs], check=True)
