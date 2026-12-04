import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cc3d  # pip install connected-components-3d
import nibabel as nib
import numpy as np

# data discovery / config / helpers shared with the lacrimal step
from musiq.autopet_postprocessing.lacrimal_removal import (
    CADS_FILE,
    CONNECTIVITY,
    DEFAULT_MASKS,
    MASK_CHOICES,
    NAMES,
    OUT_SUFFIX,
    REMOVED_SUFFIX,
    resample_cads_to_grid,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
PROSTATE_LABEL = 111  # CADS combined 1..167 map: Prostate
VOX_REMOVE_MM3 = 100.0  # lesions of this volume (mm³) or smaller are candidates for removal
OUT_JSON = "small_vol_mm3_removed.json"


def save_atomic(arr, ref_img, out_file):
    """Write to a temp name then swap in, so a rerun fully replaces the old file."""
    tmp_file = out_file.with_name(out_file.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(arr, ref_img.affine, ref_img.header), str(tmp_file))
    tmp_file.replace(out_file)


class SmallVoxRemover:
    def __init__(
        self,
        input_dirpath,
        max_mm3=VOX_REMOVE_MM3,
        multiprocessing=False,
        max_workers=5,
        limit=None,
        patient_id=None,
        masks=None,
        save_mask=True,
    ):
        self.masks = list(masks) if masks else list(DEFAULT_MASKS)
        self.save_mask = save_mask
        self.input_dirpath = input_dirpath
        self.max_mm3 = max_mm3
        self.multiprocessing = multiprocessing
        self.max_workers = max_workers
        self.limit = limit
        self.patient_id = patient_id

    # ---- discovery + dispatch ------------------------------------------- #
    def run(self):
        sub_dirs = sorted(
            dirpath
            for dirpath, _, filenames in os.walk(self.input_dirpath)
            if CADS_FILE in filenames and any(f"{m}{OUT_SUFFIX}.nii.gz" in filenames for m in self.masks)
        )
        logger.info(f"Found {len(sub_dirs)} session(s) with {CADS_FILE} + <mask>{OUT_SUFFIX} for {self.masks}")
        if self.patient_id is not None:
            sub_dirs = [d for d in sub_dirs if Path(d).parent.name == self.patient_id]
            logger.info(f"Filtering to patient_id={self.patient_id}: {len(sub_dirs)} session(s)")
        if self.limit is not None:
            sub_dirs = sub_dirs[: self.limit]
            logger.info(f"Limiting to first {len(sub_dirs)} session(s)")
        if not sub_dirs:
            return

        if self.multiprocessing:
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                results = list(executor.map(self.process_wrapper, sub_dirs))
        else:
            results = [self.process_wrapper(d) for d in sub_dirs]

        rows = [r for res in results if res for r in res]  # flatten, skip errored (None/[])
        if rows:
            per_patient = {}
            for r in rows:
                per_patient.setdefault(r["patient_id"], []).append({k: v for k, v in r.items() if k != "patient_id"})

            summary = {
                "total_sessions": len(sub_dirs),
                "small_vol_max_mm3": self.max_mm3,
                "total_patients_with_removed_lesions": len(per_patient),
                "total_removed_lesions": len(rows),
                "per_patient": [
                    {
                        "patient_id": pid,
                        "removed_lesions": sorted(
                            lesions, key=lambda les: (les["session"], les["mask_name"], les["component_id"])
                        ),
                    }
                    for pid, lesions in sorted(per_patient.items())
                ],
            }

            if self.save_mask:
                out_name = (
                    OUT_JSON if self.patient_id is None else OUT_JSON.replace(".json", f"_{self.patient_id}.json")
                )
                out_json = Path(self.input_dirpath) / out_name
                tmp = out_json.with_suffix(".json.tmp")
                with open(tmp, "w") as f:
                    json.dump(summary, f, indent=2)
                tmp.replace(out_json)
                logger.info(
                    f"\nWrote {len(rows)} removed lesion(s) across {len(per_patient)} patient(s) -> {out_json}",
                )
            else:
                logger.warning(
                    f"\n(--no-save) {len(rows)} lesion(s) would be removed across {len(per_patient)} patient(s)",
                )

            for r in rows:
                logger.info(
                    f"  {r['patient_id']}/{r['session']} [{r['mask_name']}] lesion {r['component_id']}: "
                    f"{r['volume_mm3']} mm³ ({r['voxels']} vox), touches {r['touches']}",
                )
        else:
            logger.warning("\nNo lesions removed in any session.")
        logger.info("Small-voxel removal done.")

    def process_wrapper(self, dirpath):
        try:
            return self.process_patient(dirpath)
        except Exception as e:
            logger.error(f"  !! ERROR processing {dirpath}: {e}")
            return []

    # ---- per-session work ----------------------------------------------- #
    def process_patient(self, dirpath):
        session = Path(dirpath)
        logger.info(f"\n=== {session.parent.name}/{session.name} ===")

        # load CADS once per session and reuse for every mask
        cads_img = nib.squeeze_image(nib.load(str(session / CADS_FILE)))
        cads_native = np.rint(np.asanyarray(cads_img.dataobj)).astype(np.int32)  # labels are ints
        grid_cache = {}  # masks on the same grid share one resampled CADS

        rows = []
        for mask_name in self.masks:
            rows.extend(self.process_mask(session, mask_name, cads_img, cads_native, grid_cache))
        return rows

    def process_mask(self, session, mask_name, cads_img, cads_native, grid_cache):
        tag = f"{session.parent.name}/{session.name}"
        in_path = session / f"{mask_name}{OUT_SUFFIX}.nii.gz"
        if not in_path.exists():
            logger.warning(f"  [{mask_name}] no {in_path.name} (run lacrimal_removal.py first) - skipped")
            return []

        mask_img = nib.squeeze_image(nib.load(str(in_path)))
        data = mask_img.get_fdata()
        vox_mm3 = float(np.prod(mask_img.header.get_zooms()[:3]))  # mm³ per voxel, from this scanner's PET spacing

        # resample CADS onto this mask's grid (cached per grid)
        key = (mask_img.shape, mask_img.affine.tobytes())
        if key not in grid_cache:
            grid_cache[key] = resample_cads_to_grid(cads_img, cads_native, mask_img)
        cads = grid_cache[key]
        prostate = cads == PROSTATE_LABEL

        # lesions + vectorized per-lesion stats
        cc, n = cc3d.connected_components((data > 0).astype(np.int32), connectivity=CONNECTIVITY, return_N=True)
        logger.info(
            f"  [{mask_name}] input {in_path.name} | voxel {vox_mm3:.2f} mm³ | "
            f"prostate vox on PET grid: {int(prostate.sum())} | lesions: {n}",
        )
        if n:
            stats = cc3d.statistics(cc)
            sizes, boxes = stats["voxel_counts"], stats["bounding_boxes"]
            prostate_counts = np.bincount(cc.ravel(), weights=prostate.ravel(), minlength=n + 1)

        rows, drop = [], []
        for lid in range(1, n + 1):
            vox = int(sizes[lid])
            vol_mm3 = vox * vox_mm3
            in_prostate = int(prostate_counts[lid])

            box = boxes[lid]
            local = cc[box] == lid
            vals, counts = np.unique(cads[box][local], return_counts=True)
            touches = {NAMES.get(int(v), int(v)): int(c) for v, c in zip(vals, counts, strict=False) if v != 0}

            # --- removal decision ---
            remove = vol_mm3 <= self.max_mm3 and in_prostate == 0

            # verbose per-lesion line for EVERY lesion (calibration view)
            flag = "  <-- REMOVE (small, outside prostate)" if remove else ""
            logger.info(
                f"    [{tag}] lesion {lid:>2}: {vol_mm3:>8.1f} mm³ ({vox:>6} vox) | "
                f"in prostate {in_prostate:>5} | touches {touches}{flag}",
            )

            if not remove:
                continue  # keep this lesion

            drop.append(lid)
            rows.append(
                {
                    "patient_id": session.parent.name,
                    "session": session.name,
                    "mask_name": mask_name,
                    "component_id": lid,
                    "reason": "small, outside prostate",
                    "voxels": vox,
                    "volume_mm3": round(vol_mm3, 2),
                    "in_prostate": in_prostate,
                    "touches": touches,
                }
            )

        # the small lesions are ADDED to the shared <mask>_postprocessedRemoved file (one file holds every
        # lesion removed so far). This is a union, so rerunning is safe: lesions already removed from
        # _postprocessed are not found again, and after a lacrimal rerun (fresh _postprocessed and a fresh
        # removed file) the small lesions are found again and merged in again.
        if self.save_mask and drop:
            removed_file = session / f"{mask_name}{REMOVED_SUFFIX}.nii.gz"
            dtype = mask_img.get_data_dtype()
            removed = np.isin(cc, drop)
            removed_arr = np.where(removed, data, 0)
            if removed_file.exists():
                old = np.asanyarray(nib.load(str(removed_file)).dataobj).reshape(data.shape)
                removed_arr = np.where(old > 0, old, removed_arr)
            # removed file first, _postprocessed second: a crash in between leaves the lesions in _postprocessed,
            # so a rerun finds them again and merges them again (no lesion can end up in neither file)
            save_atomic(removed_arr.astype(dtype), mask_img, removed_file)
            save_atomic(np.where(removed, 0, data).astype(dtype), mask_img, in_path)
            logger.info(f"  [{mask_name}] updated {in_path.name} (in place), added to {removed_file.name}")
        logger.info(f"  [{mask_name}] {n} lesion(s), removed {len(drop)}")
        return rows


def small_vox_removal_entrypoint():
    from musiq.utils import create_logger
    create_logger("musiq.autopet_postprocessing.small_vol_removal") 
    
    parser = argparse.ArgumentParser(
        description="Remove small lesions outside the prostate from the lacrimal-cleaned masks (<mask>_postprocessed)."
    )
    parser.add_argument(
        "--input-dirpath",
        type=str,
        required=True,
        help="Processed data root; searched recursively for sessions with CTcads + <mask>_postprocessed.",
    )
    parser.add_argument(
        "--small-vol-max-mm3",
        type=float,
        default=VOX_REMOVE_MM3,
        help="Lesions with this volume in mm³ or less (and outside prostate) are removed.",
    )
    parser.add_argument(
        "--masks",
        nargs="+",
        choices=MASK_CHOICES,
        default=DEFAULT_MASKS,
        help="Which mask(s): PETseg (SUV), PETsegSUL (SUL), PETseg_revised (doctors' annotation).",
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Log only; do not write any mask or JSON files (calibration/dry run)."
    )
    parser.add_argument(
        "--multiprocessing", action="store_true", help="Process sessions in parallel with a process pool."
    )
    parser.add_argument(
        "--max-workers", type=int, default=5, help="Max number of processes to use when --multiprocessing is set."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only process the first N sessions found (for test runs)."
    )
    parser.add_argument(
        "--patient-id",
        type=str,
        default=None,
        help="Only process sessions for this patient_id (folder name), for debugging.",
    )
    args = parser.parse_args()

    SmallVoxRemover(
        input_dirpath=args.input_dirpath,
        max_mm3=args.small_vol_max_mm3,
        multiprocessing=args.multiprocessing,
        max_workers=args.max_workers,
        limit=args.limit,
        patient_id=args.patient_id,
        masks=args.masks,
        save_mask=not args.no_save,
    ).run()


if __name__ == "__main__":
    small_vox_removal_entrypoint()