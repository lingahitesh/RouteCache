"""Run the RouteCache experiments offline, using frozen inputs by default."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path, help="New result directory")
    ap.add_argument("--collect", action="store_true", help="Recompute fold scores and PAWS diagnostics locally")
    ap.add_argument("--demo", action="store_true", help="Exercise the local API with deterministic answer fixtures")
    opt=ap.parse_args()
    out=opt.output.resolve()
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"]=os.environ["TRANSFORMERS_OFFLINE"]="1"
    from collect import collect, read
    cfg=read(HERE/"config.json")
    out.mkdir(parents=True,exist_ok=False)
    if opt.collect:
        collect(cfg,out)
    if opt.demo:
        from demo import exercise
        exercise(cfg,out)
    from report import build
    build(cfg, out if opt.collect else HERE/"evidence", out)


if __name__=="__main__":
    main()
