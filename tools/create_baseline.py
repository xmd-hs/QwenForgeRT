import argparse, sys
sys.path.insert(0, "python")
from aicraft.perf import load_json, save_json

def main():
    p=argparse.ArgumentParser();p.add_argument("current");p.add_argument("baseline");a=p.parse_args();x=load_json(a.current);save_json(x,a.baseline);print(f"baseline saved: {a.baseline}")
if __name__ == "__main__": main()
