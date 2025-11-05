
import argparse, glob, os
from collections import Counter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_dir", default="data/labels")
    args = ap.parse_args()

    counts = Counter()
    max_id = -1
    for f in glob.glob(os.path.join(args.labels_dir, "**/*.txt"), recursive=True):
        with open(f) as fh:
            for line in fh:
                line=line.strip()
                if not line: continue
                cid = int(line.split()[0])
                counts[cid]+=1
                max_id = max(max_id, cid)
    print("class id counts:", dict(counts))
    print("max class id:", max_id, "=> set nc to", max_id+1)

if __name__ == "__main__":
    main()
