"""Generate a synthetic workload series for the training example."""

import csv
import math
import random
from pathlib import Path


def main() -> None:
    target = Path("workload_aggregated_60s.csv")
    rng = random.Random(42)
    # Exclusive creation preserves any workload CSV already at this path.
    try:
        with target.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            # Window labels are elapsed seconds at one-minute intervals.
            writer.writerow(("time_window", "normalized_workload"))  # values remain in the normalized workload scale
            for minute in range(800):
                # Combine 90-minute and 25-minute cycles with uniform noise.
                workload = (
                    0.50
                    + 0.20 * math.sin(math.tau * minute / 90)
                    + 0.10 * math.sin(math.tau * minute / 25)
                    + rng.uniform(-0.03, 0.03)
                )
                writer.writerow((minute * 60, f"{workload:.8f}"))
    except FileExistsError:
        raise SystemExit(f"{target} already exists. Move it before generating demo data.")
    print(f"Synthetic workload written to {target}")


if __name__ == "__main__":
    main()
