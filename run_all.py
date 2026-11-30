"""
Master script to execute all project experiments and reproduce outputs.
Runs every script in experiments/ cleanly in isolated subprocesses.

Usage:
    python run_all.py          # Non-blocking mode (saves figures without pausing)
    python run_all.py --show   # Interactive mode (displays matplotlib plot windows)
"""

import os
import sys
import time
import argparse
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

EXPERIMENTS = [
    ("Case Study C1 (Sec 3.7: Woodland Tribes)", os.path.join("experiments", "c1_digital_humanities.py")),
    ("Exercises 7 & 8 (Star Husband & Cinderella)", os.path.join("experiments", "ex7_8_folktales.py")),
    ("Exercise 9 (Sec 3.9: 10 U.S. Universities)", os.path.join("experiments", "ex9_colleges_analysis.py")),
    ("Case Study C2 (Sec 3.8: 9-Pixel Faces)", os.path.join("experiments", "face rec.py")),
    ("Extension C3 (Handwritten Digits PCA vs. LDA)", os.path.join("experiments", "c3_digits_pca_vs_lda.py")),
]


def ensure_output_dirs():
    """Create output directories if they do not already exist."""
    os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "figures"), exist_ok=True)
    os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "tables"), exist_ok=True)


def run_all(show_plots=False):
    ensure_output_dirs()

    env = os.environ.copy()
    if not show_plots:
        # Use non-interactive backend so plt.show() does not block pipeline execution
        env["MPLBACKEND"] = "Agg"

    print("=" * 70)
    print("  LINEAR ALGEBRA GROUP 9 - FULL REPRODUCIBILITY PIPELINE")
    print("=" * 70)
    if not show_plots:
        print("[INFO] Running in non-blocking mode (outputs saved to outputs/).")
        print("[INFO] Use 'python run_all.py --show' to open interactive plots.\n")

    results = []
    total_start = time.time()

    for label, rel_path in EXPERIMENTS:
        script_path = os.path.join(PROJECT_ROOT, rel_path)
        print("-" * 70)
        print(f"[RUN] {label}")
        print(f"      Script: {rel_path}")

        if not os.path.exists(script_path):
            print(f"[SKIP] File not found: {rel_path}")
            results.append((label, "MISSING", 0.0))
            continue

        start = time.time()
        try:
            subprocess.run(
                [sys.executable, script_path],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )
            elapsed = time.time() - start
            print(f"[OK] Completed in {elapsed:.2f}s")
            results.append((label, "PASS", elapsed))
        except subprocess.CalledProcessError as err:
            elapsed = time.time() - start
            print(f"[ERROR] Failed with exit code {err.returncode} ({elapsed:.2f}s)")
            results.append((label, "FAIL", elapsed))

    total_time = time.time() - total_start
    print("\n" + "=" * 70)
    print("  PIPELINE EXECUTION SUMMARY")
    print("=" * 70)
    for label, status, elapsed in results:
        print(f"  [{status:^7}] {label:<48} ({elapsed:.2f}s)")
    print("-" * 70)
    print(f"  Total elapsed time: {total_time:.2f}s")
    print("=" * 70)

    if any(status != "PASS" for _, status, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all Group 9 Linear Algebra experiments.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib figures interactively instead of running headless.",
    )
    args = parser.parse_args()
    run_all(show_plots=args.show)