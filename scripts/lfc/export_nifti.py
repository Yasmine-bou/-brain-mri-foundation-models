"""Export the image and the model segmentations of one LFC case as NIfTI files.

The files are meant to be opened in ITK-SNAP or 3D Slicer to look at the predictions;
LFC has no ground-truth segmentation, so nothing is scored.

Input:  <lfc_dir>/<out>/img__<case>.npy and pred__<case>__<model>.npz, written by
        infer_lfc.py. These arrays are (S, A, R) on the 1 mm grid of the networks.
Output: <out-dir>/<case>_image.nii.gz and <out-dir>/<case>_seg_<model>.nii.gz,
        1 mm isotropic, RAS+ (x right, y anterior, z superior), arbitrary origin.

The image is the one the networks saw: resampled to 1 mm, cropped to the non-zero region
and z-score normalised (intensities around -3 to +3). It is not the original LFC file.

Only numpy is needed (the NIfTI-1 header is written by hand).

    python scripts/lfc/export_nifti.py ~/lfc_prepared --out out_final --case lfc-523 \\
        --out-dir ~/lfc-523_nifti \\
        --labels final_A_full=A final_B_random_full=B \\
                 final_C_pretrained_full=C final_D_full=D

Without ``--labels`` every model found for the case is exported under its folder name.
"""

import argparse
import gzip
import struct
from pathlib import Path

import numpy as np

NIFTI_TYPES = {np.dtype(np.float32): (16, 32), np.dtype(np.uint8): (2, 8)}


def write_nifti(path: Path, volume: np.ndarray) -> None:
    """Write a 3D float32 or uint8 array (x, y, z) as a gzipped NIfTI-1 file, 1 mm RAS+."""
    code, bits = NIFTI_TYPES[volume.dtype]
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)  # sizeof_hdr
    struct.pack_into("<8h", header, 40, 3, *volume.shape, 1, 1, 1, 1)  # dim
    struct.pack_into("<h", header, 70, code)  # datatype
    struct.pack_into("<h", header, 72, bits)  # bitpix
    struct.pack_into("<8f", header, 76, 1.0, 1, 1, 1, 1, 1, 1, 1)  # qfac, pixdim (mm)
    struct.pack_into("<f", header, 108, 352.0)  # vox_offset
    struct.pack_into("<f", header, 112, 1.0)  # scl_slope
    header[123] = 2  # xyzt_units: millimetres
    struct.pack_into("<h", header, 254, 1)  # sform_code: scanner
    struct.pack_into("<4f", header, 280, 1, 0, 0, 0)  # srow_x
    struct.pack_into("<4f", header, 296, 0, 1, 0, 0)  # srow_y
    struct.pack_into("<4f", header, 312, 0, 0, 1, 0)  # srow_z
    header[344:348] = b"n+1\0"
    with gzip.open(path, "wb", compresslevel=6) as fh:
        # 4 padding bytes up to vox_offset, then x-fastest voxel data (Fortran order)
        fh.write(bytes(header) + b"\0\0\0\0" + volume.tobytes(order="F"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("lfc_dir", type=Path)
    parser.add_argument("--out", default="out", help="inference output folder name")
    parser.add_argument("--case", required=True, help="for instance lfc-523")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--labels", nargs="*", default=[], help="model folder name=short name"
    )
    args = parser.parse_args()

    src = args.lfc_dir.expanduser() / args.out
    dst = args.out_dir.expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    image = np.load(src / f"img__{args.case}.npy").astype(np.float32)
    write_nifti(dst / f"{args.case}_image.nii.gz", image.transpose(2, 1, 0))

    prefix = f"pred__{args.case}__"
    models = {p.stem[len(prefix) :]: p for p in sorted(src.glob(f"{prefix}*.npz"))}
    if not models:
        raise SystemExit(f"no prediction for {args.case} in {src}")
    names = dict(item.split("=", 1) for item in args.labels)
    order = [m for m in names if m in models] or list(models)
    for model in order:
        seg = np.load(models[model])["pred"]
        assert seg.shape == image.shape, (model, seg.shape, image.shape)
        out_name = f"{args.case}_seg_{names.get(model, model)}.nii.gz"
        write_nifti(dst / out_name, seg.transpose(2, 1, 0).astype(np.uint8))
        print(out_name)
    print("ok ->", dst)


if __name__ == "__main__":
    main()
