"""Run all AAAI-27 AISI figure scripts and regenerate every PDF.

Re-run this after the background PULSE T2 full-scale job finishes to pick up
the T2 capture curve in Figure 3 automatically (fig3_capture_curve.py checks
for the output file and skips gracefully if it's not there yet or incomplete).
"""
import runpy
from pathlib import Path

SCRIPTS = [
    "fig2_modality_ladder.py",
    "fig3_capture_curve.py",
    "fig4_calibration_dca.py",
    "fig5_stratification_nri.py",
    "fig6_t3_ablation.py",
    "figS1_pulse_collapse.py",
]

HERE = Path(__file__).resolve().parent

for name in SCRIPTS:
    print(f"\n==== {name} ====")
    runpy.run_path(str(HERE / name), run_name="__main__")
