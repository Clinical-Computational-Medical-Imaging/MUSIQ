import argparse
import json
import os

from .utils import RESERVED_PROCESSED_DIRS, create_logger


def build_cohort_info(output_dirpath: str) -> dict:
    """Rebuild ``cohort_info.json`` by merging every ``patient_info.json`` (orphaned patients dropped)."""
    cohort_info = {}
    for dirpath, dirnames, filenames in os.walk(output_dirpath):
        # Don't descend into non-patient dirs (e.g. cads_staging intermediates).
        dirnames[:] = [d for d in dirnames if d not in RESERVED_PROCESSED_DIRS]
        if "patient_info.json" in filenames:
            with open(os.path.join(dirpath, "patient_info.json")) as json_file:
                patient_info = json.load(json_file)
                patient_id = patient_info.get("PatientID", "Unknown")
                cohort_info.update({patient_id: patient_info})

    with open(os.path.join(output_dirpath, "cohort_info.json"), "w") as f:
        json.dump(cohort_info, f)

    return cohort_info


def cohort_info_entrypoint():
    """Entrypoint to rebuild cohort_info.json from the processed tree without running any stage."""
    logger = create_logger("musiq.cohort_info")

    parser = argparse.ArgumentParser(description="Rebuild cohort_info.json fresh from all patient_info.json files.")
    parser.add_argument(
        "--input-dirpath-processed",
        required=True,
        help="Path to the processed output directory (root containing the per-patient folders).",
    )
    args = parser.parse_args()

    logger.info(f"Rebuilding cohort_info.json under {args.input_dirpath_processed}")
    cohort_info = build_cohort_info(args.input_dirpath_processed)
    logger.info(f"Wrote cohort_info.json with {len(cohort_info)} patient(s).")


if __name__ == "__main__":
    cohort_info_entrypoint()
