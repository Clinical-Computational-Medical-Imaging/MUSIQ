import logging
import os

import matplotlib.pyplot as plt
import pandas as pd

from .cohort_info import build_cohort_info
from .utils import list_patient_dirs

logger = logging.getLogger(__name__)


class PlotSummary:
    def __init__(self, input_dirpath_processed: str | os.PathLike) -> None:
        """Generate dual-axis plots comparing FDG and PSMA metrics over time."""
        self.input_dirpath_processed = input_dirpath_processed

    def run(self) -> None:
        if not os.path.exists(self.input_dirpath_processed):
            raise FileNotFoundError(f"Root directory {self.input_dirpath_processed} does not exist.")

        for folder in list_patient_dirs(self.input_dirpath_processed):
            folder_path = os.path.join(self.input_dirpath_processed, folder)
            logger.info(f"Processing folder: {folder_path}")
            try:
                self.process_folder(folder_path)
            except Exception as e:
                logger.info(f"Error processing folder {folder_path}: {e}")
                continue

    def process_folder(self, folder_path: str | os.PathLike) -> None:
        csv_data = f"{folder_path}/patient_radiomics.csv"
        output_dir = f"{folder_path}/plots"
        os.makedirs(output_dir, exist_ok=True)

        if not os.path.exists(csv_data):
            logger.info(f"CSV file not found in {folder_path}, skipping...")
            return

        df = pd.read_csv(csv_data, parse_dates=["Date"])

        metrics = [
            "Dmax",
            "LesionCount",
            "SUVmax",
            "SUVmean",
            "SUVpeak",
            "SUVstd",
            "TLG",
            "TMTV",
            "SurfaceArea",
            "MTV2.5",
            "MTV3.0",
            "MTV3.5",
            "MTV4.0",
            "MTV30",
            "MTV40",
            "MTV41",
            "MTV50",
            "SDmax",
        ]

        for metric in metrics:
            fig, ax1 = plt.subplots(figsize=(8, 5))
            ax2 = ax1.twinx()

            fdg = df[
                df["Radiopharmaceutical"].isin(["FDG", "Fluorodeoxyglucose", "FDG -- fluorodeoxyglucose"])
            ].set_index("Date")[metric]
            psma = df[df["Radiopharmaceutical"] == "PSMA"].set_index("Date")[metric]

            ax1.plot(fdg.index, fdg.values, marker="o", label="FDG", color="blue")
            ax2.plot(psma.index, psma.values, marker="s", label="PSMA", color="orange")

            ax1.set_xlabel("Date")
            ax1.set_ylabel(f"{metric} (FDG)")
            ax2.set_ylabel(f"{metric} (PSMA)")

            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

            plt.title(f"{metric} over Time: FDG vs PSMA")
            plt.tight_layout()
            fname = os.path.join(output_dir, f"{metric}_dualaxis.png")
            plt.savefig(fname)
            plt.close(fig)


def plot_summary_entrypoint() -> None:
    """Entry point to run the script without full workflow."""
    from .utils import create_logger

    global logger
    logger = create_logger("musiq.plot_summary")

    import argparse

    parser = argparse.ArgumentParser(description="TBD")
    parser.add_argument("--input-dirpath-processed", help="Path to root directory.", required=True)
    args = parser.parse_args()

    PlotSummary(
        input_dirpath_processed=args.input_dirpath_processed,
    ).run()

    logger.info(f"Rebuilding cohort_info.json under {args.input_dirpath_processed}")
    cohort_info = build_cohort_info(args.input_dirpath_processed)
    logger.info(f"Wrote cohort_info.json with {len(cohort_info)} patient(s).")


if __name__ == "__main__":
    plot_summary_entrypoint()
