"""Easy 10x10 levels with 1, 2 and 3 boxes, for the start of the curriculum
(every Boxoban level has 4 boxes). Writes data/generated/boxes{1,2,3}.txt.

    python -m scripts.make_curriculum [levels per box count]
"""

import os
import random
import sys

from soko.generate import generate
from soko.rules import write_levels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    out = os.path.join(ROOT, "data", "generated")
    os.makedirs(out, exist_ok=True)
    for nb in (1, 2, 3):
        rng = random.Random(100 + nb)
        seen, levels = set(), []
        while len(levels) < n:
            rows = generate(rng, 10, 10, nb, floor_frac=0.5)
            key = "\n".join(rows)
            if key not in seen:
                seen.add(key)
                levels.append((f"gen{nb}/{len(levels)}", rows))
        write_levels(os.path.join(out, f"boxes{nb}.txt"), levels)
        print(f"data/generated/boxes{nb}.txt: {n} levels")


if __name__ == "__main__":
    main()
