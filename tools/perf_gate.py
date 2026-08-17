import argparse, sys
sys.path.insert(0, "python")
from aicraft.perf import check_compatibility, check_regression, load_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--current",required=True);p.add_argument("--baseline",required=True);p.add_argument("--max-slowdown",type=float,default=.05);p.add_argument("--allow-incompatible",action="store_true");a=p.parse_args()
    current,baseline=load_json(a.current),load_json(a.baseline)
    incompatible=check_compatibility(current,baseline)
    if incompatible and not a.allow_incompatible: print({"incompatible_baseline": incompatible}); return 2
    failures=check_regression(current,baseline,a.max_slowdown)
    if failures: print(failures); return 1
    print("performance gate passed"); return 0
if __name__ == "__main__": raise SystemExit(main())
