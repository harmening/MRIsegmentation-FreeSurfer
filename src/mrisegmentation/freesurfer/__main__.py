"""Command-line interface of the FreeSurfer path: one subcommand per step.

Every step reads files and writes files. None calls a FreeSurfer program: the
steps read the outputs of ``recon-all``, SAMSEG, ``mri_surf2surf``,
``mri_surf2volseg`` and ``mri_warp_convert`` with nibabel.
"""

import argparse
import json
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np

BRAIN_SURFACES = ("pial", "mid", "white")
SAMSEG_ATLAS_NAMES = ("charm-combined", "default")
HEMISPHERES = ("lh", "rh")
FORMAT_VERSION = 1
PIPELINE = "MRIsegmentation-FreeSurfer"
# Folder of the atlas annotations in the package image.
ATLAS_SOURCE_DIR = os.environ.get("MRISEGMENTATION_ATLAS_DIR")


def mask_path(directory: str | Path, tissue: str) -> Path:
    return Path(directory) / f"mask_{tissue}.nii"


def annot_path(directory: str | Path, atlas: str, hemisphere: str) -> Path:
    from mrisegmentation import parcellation

    return Path(directory) / Path(parcellation.ATLASES[atlas][hemisphere][0]).name


def checked_atlas(annot_dir: str | Path, atlas: str, hemisphere: str):
    from mrisegmentation import parcellation

    annot = annot_path(annot_dir, atlas, hemisphere)
    expected = parcellation.ATLASES[atlas][hemisphere][1]
    if parcellation.sha256(annot) != expected:
        raise ValueError(f"{annot}: SHA256 differs from {expected}.")
    return parcellation.read_atlas(annot, hemisphere)


def on_grid(path: str | Path, grid) -> np.ndarray:
    """The data of an image that must lie on ``grid``."""
    from mrisegmentation.freesurfer import volumes

    image = nib.load(path)
    if not volumes.Grid.of(image).same_as(grid):
        raise ValueError(f"{path} is not on the grid of the input image.")
    return np.asarray(image.dataobj)


def run_ribbon_cortex(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import volumes

    aseg = nib.load(args.aseg)
    ribbon = nib.load(args.ribbon)
    if not volumes.Grid.of(ribbon).same_as(volumes.Grid.of(aseg)):
        raise ValueError(f"{args.ribbon} is not on the grid of {args.aseg}.")
    labels, changed = volumes.cortex_from_ribbon(
        np.asarray(aseg.dataobj), np.asarray(ribbon.dataobj)
    )
    nib.save(nib.MGHImage(labels, aseg.affine, aseg.header), args.out)
    print(json.dumps({"ribbon_cortex_over_extracerebral_csf": changed}))


def run_medial_wall(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import volumes

    cortex_input = nib.load(args.cortex_input)
    source = nib.load(args.labels)
    if not volumes.Grid.of(source).same_as(volumes.Grid.of(cortex_input)):
        raise ValueError(f"{args.labels} is not on the grid of {args.cortex_input}.")
    labels, changed = volumes.medial_wall_cortex(
        np.asarray(cortex_input.dataobj), np.asarray(source.dataobj)
    )
    nib.save(nib.MGHImage(labels, source.affine, source.header), args.out)
    print(json.dumps({"medial_wall_voxels": changed}))


def run_transfer(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation
    from mrisegmentation.freesurfer import volumes

    atlases = {h: checked_atlas(args.annot_dir, args.atlas, h) for h in HEMISPHERES}
    source = nib.load(args.labels)
    grid = volumes.Grid.of(nib.load(args.image))
    labels = np.asarray(source.dataobj).astype(np.int32)
    label_tissue = volumes.transfer_tissue_codes(
        np.unique(labels).tolist(), parcellation.cortex_codes(atlases)
    )
    moved, stats = volumes.transfer_tissue_then_label(
        labels, volumes.Grid.of(source), grid, label_tissue
    )
    nib.save(volumes.nifti(moved, grid), args.out)
    print(json.dumps({"source_shape": list(labels.shape), "shape": list(grid.shape), **stats}))


def run_masks(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation
    from mrisegmentation.freesurfer import volumes

    grid = volumes.Grid.of(nib.load(args.image))
    labels = on_grid(args.labels, grid).astype(np.int32)
    samseg = on_grid(args.samseg, grid).astype(np.int32)
    atlases = {h: checked_atlas(args.annot_dir, args.atlas, h) for h in HEMISPHERES}
    parcel_codes = parcellation.cortex_codes(atlases)
    brain = volumes.brain_tissue(labels, parcel_codes)
    table, _ = volumes.SAMSEG_ATLASES[args.samseg_atlas]
    codes, stats = volumes.tissue_volume(
        brain, samseg, fill_slices=not args.no_slice_fill, samseg_table=table
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for code, tissue in enumerate(volumes.TISSUES, start=1):
        nib.save(volumes.nifti((codes == code).astype(np.uint8), grid), mask_path(out, tissue))
        stats.setdefault("voxels", {})[tissue] = int(np.sum(codes == code))

    gray_or_white = np.isin(codes, [volumes.TISSUE_CODE["gray"], volumes.TISSUE_CODE["white"]])
    labelled = np.where(gray_or_white, labels, 0).astype(np.int16)
    stats["mask_voxels_with_a_label_of_another_tissue"] = int(
        np.sum(gray_or_white & (brain != codes))
    )
    nib.save(volumes.nifti(labelled, grid), out / f"parcellation_{args.atlas}.nii")
    color_table = parcellation.volume_color_table(
        labelled, atlases, parcellation.read_color_table(args.color_table)
    )
    parcellation.write_color_table(out / f"parcellation_{args.atlas}_lut.txt", color_table)
    stats["parcellation_codes"] = len(color_table)
    print(json.dumps({"samseg_atlas": args.samseg_atlas, **stats}))


def run_surfaces(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import surfaces

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference = nib.load(mask_path(args.masks_dir, "gray"))
    affine = reference.affine
    head = np.zeros(reference.shape, dtype=bool)
    for tissue in ("air", "skin", "bone", "csf", "gray", "white"):
        head |= np.asarray(nib.load(mask_path(args.masks_dir, tissue)).dataobj) > 0
    vertices, faces, spacing = surfaces.scalp_surface(head, args.num_scalp_vertices)
    surfaces.write_obj(out / "mask_scalp.obj", vertices + 1.0, faces)

    cortex = surfaces.reduced_cortex(args.subject_dir, args.cortex_vertices // 2)
    for name in BRAIN_SURFACES:
        world, cortex_faces = surfaces.join_hemispheres(cortex, name)
        surfaces.write_obj(
            out / f"cortex_{name}.obj", surfaces.world_to_obj_ijk(world, affine), cortex_faces
        )
    world, cortex_faces = surfaces.join_hemispheres(cortex, args.brain_surface)
    surfaces.write_obj(
        out / "mask_brain.obj", surfaces.world_to_obj_ijk(world, affine), cortex_faces
    )
    inflated, cortex_faces = surfaces.join_hemispheres(cortex, "inflated")
    surfaces.write_obj(out / "cortex_inflated.obj", inflated, cortex_faces)
    subset = {hemisphere: cortex[hemisphere]["index"].tolist() for hemisphere in HEMISPHERES}
    Path(args.subset_out).write_text(json.dumps(subset))
    print(
        json.dumps(
            {
                "scalp_vertices": len(vertices),
                "scalp_faces": len(faces),
                "scalp_spacing_voxels": spacing,
                "scalp_euler_number": surfaces.euler_number(faces, len(vertices)),
                "cortex_vertices": {h: len(cortex[h]["index"]) for h in cortex},
                "brain_surface": args.brain_surface,
            }
        )
    )


def run_atlas(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation

    for hemisphere in HEMISPHERES:
        path = parcellation.fetch_atlas(
            args.atlas,
            hemisphere,
            annot_path(args.out_dir, args.atlas, hemisphere),
            args.source_dir,
        )
        print(path)


def subject_annot_path(directory: str | Path, atlas: str, hemisphere: str) -> Path:
    return Path(directory) / f"{hemisphere}.{atlas}.annot"


def run_parcels(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation

    subset = json.loads(Path(args.subset).read_text())
    labels, atlases = {}, {}
    for hemisphere in HEMISPHERES:
        atlases[hemisphere] = checked_atlas(args.annot_dir, args.atlas, hemisphere)
        full = parcellation.subject_labels(
            subject_annot_path(args.subject_annot_dir, args.atlas, hemisphere),
            atlases[hemisphere],
            hemisphere,
        )
        labels[hemisphere] = full[np.asarray(subset[hemisphere], dtype=np.int64)]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    entries = parcellation.parcels_entries(labels, atlases)
    parcellation.write_json(out / "parcels.json", entries)
    print(json.dumps({"parcels": len(entries)}))


def run_deformations(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import mni, volumes

    reference = nib.load(mask_path(args.masks_dir, "gray"))
    grid = volumes.Grid.of(reference)
    head = np.zeros(grid.shape, dtype=bool)
    for tissue in volumes.TISSUES:
        head |= np.asarray(nib.load(mask_path(args.masks_dir, tissue)).dataobj) > 0
    if args.registration == "synthmorph":
        if not (args.warp and args.inverse_warp):
            raise SystemExit("synthmorph needs --warp and --inverse-warp")
        to_mni152, to_native = mni.synthmorph_maps(args.warp, args.inverse_warp)
    else:
        if not args.subject_dir:
            raise SystemExit("talairach needs --subject-dir")
        xfm = Path(args.subject_dir) / "mri" / "transforms" / "talairach.xfm"
        to_mni152, to_native = mni.talairach_maps(xfm)
    y, iy = mni.deformation_fields(to_mni152, to_native, head, grid)
    nib.save(y, args.y_out)
    nib.save(iy, args.iy_out)
    print(
        json.dumps(
            {
                "registration": args.registration,
                "y_shape": list(y.shape),
                "y_affine": y.affine.tolist(),
            }
        )
    )


def freesurfer_version(build_stamp: str) -> str:
    """``8.2.0-20260314-d932c45`` of ``freesurfer-linux-rocky8_x86_64-8.2.0-20260314-d932c45``."""
    match = re.search(r"(\d+\.\d+\.\d+\S*)", build_stamp)
    if match is None:
        raise ValueError(f"no version in the build stamp {build_stamp!r}")
    return match.group(1)


def run_segmentation_json(args: argparse.Namespace) -> None:
    from mrisegmentation import __version__
    from mrisegmentation.freesurfer import mni, volumes

    stamp = (Path(args.subject_dir) / "scripts" / "build-stamp.txt").read_text().strip()
    content = {
        "format_version": FORMAT_VERSION,
        "pipeline": PIPELINE,
        "version": __version__,
        "tools": {
            "freesurfer": freesurfer_version(stamp),
            "samseg_atlas": volumes.SAMSEG_ATLASES[args.samseg_atlas][1],
        },
        "mni_registration": args.mni_registration,
        "template_space": mni.TEMPLATE_SPACES[args.mni_registration],
    }
    Path(args.out).write_text(json.dumps(content, indent=1) + "\n")
    print(json.dumps(content))


def build_parser() -> argparse.ArgumentParser:
    from mrisegmentation.freesurfer.mni import REGISTRATIONS

    parser = argparse.ArgumentParser(
        prog="mrisegmentation-freesurfer",
        description="Head model files on the grid of the input T1 from FreeSurfer's outputs.",
    )
    steps = parser.add_subparsers(dest="step", required=True)

    ribbon = steps.add_parser(
        "ribbon-cortex", help="aseg with ribbon cortex where aseg says CSF outside the brain"
    )
    ribbon.add_argument("--aseg", required=True, help="aseg.mgz of the subject")
    ribbon.add_argument("--ribbon", required=True, help="ribbon.mgz of the subject")
    ribbon.add_argument("--out", required=True, help="the changed copy of aseg (.mgz)")
    ribbon.set_defaults(func=run_ribbon_cortex)

    medial = steps.add_parser(
        "medial-wall", help="medial-wall codes where mri_surf2volseg leaves cortex unlabelled"
    )
    medial.add_argument("--cortex-input", required=True, help="the --i volume of mri_surf2volseg")
    medial.add_argument("--labels", required=True, help="the output of mri_surf2volseg")
    medial.add_argument("--out", required=True, help="the labelled volume (.mgz)")
    medial.set_defaults(func=run_medial_wall)

    transfer = steps.add_parser(
        "transfer", help="a labelled volume moved onto the grid of the input T1, tissue first"
    )
    transfer.add_argument("--labels", required=True, help="labelled volume, any grid")
    transfer.add_argument(
        "--image", required=True, help="the input T1; its grid is the output grid"
    )
    transfer.add_argument("--annot-dir", required=True, help="atlas files (atlas step)")
    transfer.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    transfer.add_argument("--out", required=True, help="labelled volume on the input grid (.nii)")
    transfer.set_defaults(func=run_transfer)

    masks = steps.add_parser(
        "masks",
        help="six disjoint tissue masks and the labelled volume of the atlas on the input grid",
    )
    masks.add_argument("--image", required=True, help="the input T1; its grid is the output grid")
    masks.add_argument(
        "--labels", required=True, help="labelled volume on the input grid (transfer step)"
    )
    masks.add_argument("--samseg", required=True, help="SAMSEG seg.mgz on the input grid")
    masks.add_argument(
        "--samseg-atlas",
        choices=SAMSEG_ATLAS_NAMES,
        default="charm-combined",
        help="SAMSEG atlas that made --samseg (its label table)",
    )
    masks.add_argument("--annot-dir", required=True, help="atlas files (atlas step)")
    masks.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    masks.add_argument("--color-table", required=True, help="FreeSurferColorLUT.txt")
    masks.add_argument("--out-dir", required=True, help="folder of mask_<tissue>.nii")
    masks.add_argument(
        "--no-slice-fill", action="store_true", help="fill only 3-D cavities of the head mask"
    )
    masks.set_defaults(func=run_masks)

    surf = steps.add_parser(
        "surfaces", help="scalp, reduced cortex (white, pial, mid, inflated) as OBJ"
    )
    surf.add_argument("--subject-dir", required=True, help="FreeSurfer subject directory")
    surf.add_argument("--masks-dir", required=True, help="folder of mask_<tissue>.nii")
    surf.add_argument("--out-dir", required=True, help="folder of the OBJ files")
    surf.add_argument(
        "--subset-out", required=True, help="cortex_subset.json: kept vertices per hemisphere"
    )
    surf.add_argument("--brain-surface", choices=BRAIN_SURFACES, default="mid")
    surf.add_argument("--cortex-vertices", type=int, default=25000, help="both hemispheres")
    surf.add_argument("--num-scalp-vertices", type=int, default=15000, help="approximate")
    surf.set_defaults(func=run_surfaces)

    atlas = steps.add_parser("atlas", help="an fsaverage atlas, checked by SHA256")
    atlas.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    atlas.add_argument("--out-dir", required=True, help="folder of the atlas files")
    atlas.add_argument(
        "--source-dir",
        default=ATLAS_SOURCE_DIR,
        help="folder to copy the files from (default: $MRISEGMENTATION_ATLAS_DIR); "
        "without it they are downloaded",
    )
    atlas.set_defaults(func=run_atlas)

    parcels = steps.add_parser("parcels", help="parcels.json of an fsaverage atlas")
    parcels.add_argument(
        "--subject-annot-dir",
        required=True,
        help="?h.<atlas>.annot of the subject, mapped from fsaverage (mri_surf2surf)",
    )
    parcels.add_argument("--subset", required=True, help="cortex_subset.json (surfaces step)")
    parcels.add_argument("--annot-dir", required=True, help="atlas files (atlas step)")
    parcels.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    parcels.add_argument("--out-dir", required=True, help="folder of parcels.json")
    parcels.set_defaults(func=run_parcels)

    deform = steps.add_parser("deformations", help="y_ and iy_ (SPM format) to and from MNI152")
    deform.add_argument("--registration", choices=REGISTRATIONS, default="talairach")
    deform.add_argument(
        "--warp", help="synthmorph: forward warp as RAS displacement (mri_warp_convert --outras)"
    )
    deform.add_argument("--inverse-warp", help="synthmorph: inverse warp as RAS displacement")
    deform.add_argument("--subject-dir", help="talairach: FreeSurfer subject directory")
    deform.add_argument("--masks-dir", required=True, help="folder of mask_<tissue>.nii")
    deform.add_argument("--y-out", required=True, help="y_ field (MNI152 to native)")
    deform.add_argument("--iy-out", required=True, help="iy_ field (native to MNI152)")
    deform.set_defaults(func=run_deformations)

    record = steps.add_parser(
        "segmentation-json", help="segmentation.json: pipeline, versions, MNI152 registration"
    )
    record.add_argument("--subject-dir", required=True, help="FreeSurfer subject directory")
    record.add_argument("--samseg-atlas", choices=SAMSEG_ATLAS_NAMES, default="charm-combined")
    record.add_argument("--mni-registration", choices=REGISTRATIONS, default="talairach")
    record.add_argument("--out", required=True, help="segmentation.json")
    record.set_defaults(func=run_segmentation_json)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
