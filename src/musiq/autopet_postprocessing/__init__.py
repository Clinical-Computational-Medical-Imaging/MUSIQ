import argparse

from .arm_lesions import ArmLesionRemover
from .lacrimal_removal import DEFAULT_MASKS as _DEFAULT_MASKS
from .lacrimal_removal import MASK_CHOICES, MIN_LAC_VOX_DEFAULT, NEAR_MM_DEFAULT, LacrimalRemover
from .small_vox_removal import VOX_REMOVE_MM3, SmallVoxRemover

from ..utils import create_logger
from ..workflow import build_cohort_info

logger = create_logger("musiq.autopet_postprocessing")

def autopet_postprocessing_entrypoint() -> None:
    """Run all three AutoPET postprocessing steps in order: lacrimal → arm → small-vox."""
    from musiq.utils import create_logger          
    create_logger("musiq.autopet_postprocessing")   
    
    parser = argparse.ArgumentParser(
        description=(
            "Run all AutoPET postprocessing steps in sequence: "
            "lacrimal-gland FP removal, arm-lesion removal, small-voxel removal."
        )
    )
    parser.add_argument(
        "--input-dirpath",
        type=str,
        required=True,
        help="Processed data root; searched recursively for sessions.",
    )
    parser.add_argument(
        "--masks",
        nargs="+",
        choices=MASK_CHOICES,
        default=list(_DEFAULT_MASKS),
        help="Which mask(s) to clean: PETseg (SUV), PETsegSUL (SUL), PETseg_revised (doctors' annotation).",
    )
    parser.add_argument(
        "--multiprocessing",
        action="store_true",
        help="Process sessions in parallel with a process pool.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=30,
        help="Worker processes per step when --multiprocessing is set (default: 30).",
    )
    parser.add_argument(
        "--near-mm",
        type=float,
        default=NEAR_MM_DEFAULT,
        help="Proximity radius (mm) for the near-lacrimal-gland fat/subcutaneous rule.",
    )
    parser.add_argument(
        "--min-lac-vox",
        type=int,
        default=MIN_LAC_VOX_DEFAULT,
        help="Remove a lesion overlapping >= this many lacrimal voxels.",
    )
    parser.add_argument(
        "--small-vol-max-mm3",
        type=float,
        default=VOX_REMOVE_MM3,
        help="Lesions with this volume in mm³ or less (and outside prostate) are removed.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Log only; do not write any mask files (calibration/dry run).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N sessions found (for test runs).",
    )
    parser.add_argument(
        "--patient-id",
        type=str,
        default=None,
        help="Only process sessions for this patient_id folder, for debugging.",
    )
    args = parser.parse_args()

    save = not args.no_save

    LacrimalRemover(
        input_dirpath=args.input_dirpath,
        near_mm=args.near_mm,
        min_lac_vox=args.min_lac_vox,
        multiprocessing=args.multiprocessing,
        max_workers=args.max_workers,
        limit=args.limit,
        patient_id=args.patient_id,
        masks=args.masks,
        save_mask=save,
    ).run()

    ArmLesionRemover(
        input_dirpath=args.input_dirpath,
        multiprocessing=args.multiprocessing,
        max_workers=args.max_workers,
        limit=args.limit,
        patient_id=args.patient_id,
        masks=args.masks,
        save_mask=save,
    ).run()

    SmallVoxRemover(
        input_dirpath=args.input_dirpath,
        max_mm3=args.small_vol_max_mm3,
        multiprocessing=args.multiprocessing,
        max_workers=args.max_workers,
        limit=args.limit,
        patient_id=args.patient_id,
        masks=args.masks,
        save_mask=save,
    ).run()

    logger.info(f"Rebuilding cohort_info.json under {args.input_dirpath_processed}")
    cohort_info = build_cohort_info(args.input_dirpath_processed)
    logger.info(f"Wrote cohort_info.json with {len(cohort_info)} patient(s).")


if __name__ == "__main__":
    autopet_postprocessing_entrypoint()
