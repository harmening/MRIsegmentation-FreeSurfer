"""Command-line interface of the FreeSurfer path: one subcommand per step.

Every step reads files and writes files. None calls a FreeSurfer program: the
steps read the outputs of ``recon-all``, SAMSEG, ``mri_surf2surf`` and
``mri_aparc2aseg`` with nibabel.
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

BRAIN_SURFACES = ("pial", "mid", "white")
SAMSEG_ATLAS_NAMES = ("charm-combined", "default")


def parse_box(text: str) -> dict[str, list[float]]:
    """``x0,x1,y0,y1,z0,z1`` in world mm as an erase box."""
    values = [float(v) for v in text.split(",")]
    if len(values) != 6:
        raise argparse.ArgumentTypeError(f"a box needs six numbers x0,x1,y0,y1,z0,z1: {text!r}")
    return {"x": values[0:2], "y": values[2:4], "z": values[4:6]}


def run_grid(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer.volumes import t1_on_output_grid

    image, changed = t1_on_output_grid(nib.load(args.t1), args.erase, args.spacing)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, args.out)
    print(json.dumps({"shape": list(image.shape), "erased_voxels_per_box": changed}))


def mask_path(directory: str | Path, tissue: str) -> Path:
    return Path(directory) / f"mask_{tissue}.nii"


def run_masks(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import volumes

    subject = Path(args.subject_dir)
    reference = nib.load(args.grid)
    grid = volumes.Grid.of(reference)
    orig = nib.load(subject / "mri" / "aseg.mgz")
    labels, ribbon_stats = volumes.brain_labels(
        np.asarray(orig.dataobj), np.asarray(nib.load(subject / "mri" / "ribbon.mgz").dataobj)
    )
    brain, transfer_stats = volumes.transfer_labels(labels, volumes.Grid.of(orig), grid)
    samseg_image = nib.load(args.samseg)
    if samseg_image.shape[:3] != grid.shape or not np.allclose(
        samseg_image.affine, grid.affine, atol=1e-4
    ):
        raise ValueError(f"{args.samseg} is not on the grid of {args.grid}.")
    samseg = np.asarray(samseg_image.dataobj).astype(np.int32)
    table, _ = volumes.SAMSEG_ATLASES[args.samseg_atlas]
    codes, stats = volumes.tissue_volume(
        brain, samseg, fill_slices=not args.no_slice_fill, samseg_table=table
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for code, tissue in enumerate(volumes.TISSUES, start=1):
        image = volumes.nifti((codes == code).astype(np.uint8), grid)
        nib.save(image, mask_path(out, tissue))
        stats.setdefault("voxels", {})[tissue] = int(np.sum(codes == code))
    print(
        json.dumps(
            {
                "samseg_atlas": args.samseg_atlas,
                "ribbon": ribbon_stats,
                "transfer": transfer_stats,
                **stats,
            }
        )
    )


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
    subset = {hemisphere: cortex[hemisphere]["index"].tolist() for hemisphere in ("lh", "rh")}
    (out / "cortex_subset.json").write_text(json.dumps(subset))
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


def annot_path(directory: str | Path, atlas: str, hemisphere: str) -> Path:
    from mrisegmentation import parcellation

    return Path(directory) / Path(parcellation.ATLASES[atlas][hemisphere][0]).name


def run_atlas(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation

    for hemisphere in ("lh", "rh"):
        path = parcellation.fetch_atlas(
            args.atlas, hemisphere, annot_path(args.out_dir, args.atlas, hemisphere)
        )
        print(path)


def checked_atlas(annot_dir: str | Path, atlas: str, hemisphere: str):
    from mrisegmentation import parcellation

    annot = annot_path(annot_dir, atlas, hemisphere)
    expected = parcellation.ATLASES[atlas][hemisphere][1]
    if parcellation.sha256(annot) != expected:
        raise ValueError(f"{annot}: SHA256 differs from {expected}.")
    return parcellation.read_atlas(annot, hemisphere)


def subject_annot_path(directory: str | Path, atlas: str, hemisphere: str) -> Path:
    return Path(directory) / f"{hemisphere}.{atlas}.annot"


# Files of a subject directory and of fsaverage that mri_surf2surf and mri_aparc2aseg read
SUBJECT_FILES = (
    "mri/aseg.mgz",
    "mri/ribbon.mgz",
    *(f"surf/{h}.{name}" for h in ("lh", "rh") for name in ("white", "pial", "sphere.reg")),
)
FSAVERAGE_FILES = tuple(f"surf/{h}.{name}" for h in ("lh", "rh") for name in ("sphere.reg", "orig"))


def link_files(source: Path, names: tuple[str, ...], destination: Path) -> None:
    """Symbolic links ``destination/<name>`` to ``source/<name>``, replacing old links."""
    for name in names:
        target = source.absolute() / name
        if not target.is_file():
            raise FileNotFoundError(target)
        link = destination / name
        link.parent.mkdir(parents=True, exist_ok=True)
        partial = link.with_name(link.name + ".partial")
        partial.unlink(missing_ok=True)
        partial.symlink_to(target)
        partial.replace(link)


def run_subject_links(args: argparse.Namespace) -> None:
    subjects = Path(args.out_dir)
    link_files(Path(args.subject_dir), SUBJECT_FILES, subjects / args.name)
    (subjects / args.name / "label").mkdir(exist_ok=True)
    link_files(Path(args.fsaverage_dir), FSAVERAGE_FILES, subjects / "fsaverage")
    print(
        json.dumps({"subjects_dir": str(subjects), "links": len(SUBJECT_FILES + FSAVERAGE_FILES)})
    )


def run_parcels(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation

    subset = json.loads(Path(args.subset).read_text())
    labels, atlases = {}, {}
    for hemisphere in ("lh", "rh"):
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
    for hemisphere, atlas in atlases.items():
        side = parcellation.LABELMAP_HEMISPHERE[hemisphere]
        parcellation.write_json(
            out / f"fsaverage6.{side}.{args.atlas}.labelmap.json",
            parcellation.labelmap_entries(atlas),
        )
    print(json.dumps({"parcels": len(entries)}))


def run_parcellation(args: argparse.Namespace) -> None:
    from mrisegmentation import parcellation
    from mrisegmentation.freesurfer import volumes

    atlases = {h: checked_atlas(args.annot_dir, args.atlas, h) for h in ("lh", "rh")}
    source_image = nib.load(args.volume)
    source = np.asarray(source_image.dataobj).astype(np.int32)
    gray = nib.load(mask_path(args.masks_dir, "gray"))
    grid = volumes.Grid.of(gray)
    tissue = np.zeros(grid.shape, dtype=np.uint8)
    for name in ("gray", "white"):
        mask = np.asarray(nib.load(mask_path(args.masks_dir, name)).dataobj) > 0
        tissue[mask] = volumes.TISSUE_CODE[name]
    present = np.unique(source).tolist()
    label_tissue = volumes.label_tissue_codes(present, parcellation.cortex_codes(atlases))
    labels, stats = volumes.transfer_labels_within_tissues(
        source, volumes.Grid.of(source_image), grid, tissue, label_tissue
    )
    labels, stats["filled"] = volumes.fill_from_nearest_of_tissue(labels, tissue, grid.spacing)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nib.save(volumes.nifti(labels.astype(np.int16), grid), out / f"parcellation_{args.atlas}.nii")
    table = parcellation.volume_color_table(
        labels, atlases, parcellation.read_color_table(args.color_table)
    )
    parcellation.write_color_table(out / f"parcellation_{args.atlas}_lut.txt", table)
    print(json.dumps({"source_labels": len(present), "codes": len(table), **stats}))


def run_deformations(args: argparse.Namespace) -> None:
    from mrisegmentation.freesurfer import mni, volumes

    reference = nib.load(mask_path(args.masks_dir, "gray"))
    grid = volumes.Grid.of(reference)
    head = np.zeros(grid.shape, dtype=bool)
    for tissue in volumes.TISSUES:
        head |= np.asarray(nib.load(mask_path(args.masks_dir, tissue)).dataobj) > 0
    xfm = Path(args.subject_dir) / "mri" / "transforms" / "talairach.xfm"
    y, iy = mni.deformation_fields(xfm, head, grid)
    nib.save(y, args.y_out)
    nib.save(iy, args.iy_out)
    print(json.dumps({"y_shape": list(y.shape), "y_affine": y.affine.tolist()}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrisegmentation-freesurfer",
        description="Files of a cedalion head model from a FreeSurfer subject directory.",
    )
    steps = parser.add_subparsers(dest="step", required=True)

    grid = steps.add_parser(
        "grid", help="native T1 resampled to the output grid, boxes erased (SAMSEG input)"
    )
    grid.add_argument("--t1", required=True, help="native T1 (the input of recon-all)")
    grid.add_argument("--out", required=True, help="T1 on the output grid (NIfTI)")
    grid.add_argument(
        "--erase",
        type=parse_box,
        action="append",
        default=[],
        metavar="x0,x1,y0,y1,z0,z1",
        help="box in world mm set to zero before SAMSEG (repeatable)",
    )
    grid.add_argument("--spacing", type=float, default=1.0, help="voxel size in mm")
    grid.set_defaults(func=run_grid)

    masks = steps.add_parser(
        "masks", help="six disjoint tissue masks on the output grid (aseg, ribbon, SAMSEG)"
    )
    masks.add_argument("--subject-dir", required=True, help="FreeSurfer subject directory")
    masks.add_argument("--samseg", required=True, help="SAMSEG seg.mgz on the output grid")
    masks.add_argument("--grid", required=True, help="image on the output grid (grid step)")
    masks.add_argument(
        "--samseg-atlas",
        choices=SAMSEG_ATLAS_NAMES,
        default="charm-combined",
        help="SAMSEG atlas that made --samseg (its label table)",
    )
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
    surf.add_argument("--brain-surface", choices=BRAIN_SURFACES, default="mid")
    surf.add_argument("--cortex-vertices", type=int, default=25000, help="both hemispheres")
    surf.add_argument("--num-scalp-vertices", type=int, default=15000, help="approximate")
    surf.set_defaults(func=run_surfaces)

    atlas = steps.add_parser("atlas", help="download an fsaverage atlas, checked by SHA256")
    atlas.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    atlas.add_argument("--out-dir", required=True, help="folder of the atlas files")
    atlas.set_defaults(func=run_atlas)

    links = steps.add_parser(
        "subject-links",
        help="subjects directory of links to a subject's files and to fsaverage, own label/",
    )
    links.add_argument("--subject-dir", required=True, help="FreeSurfer subject directory")
    links.add_argument("--name", required=True, help="subject name in the new directory")
    links.add_argument(
        "--fsaverage-dir", required=True, help="fsaverage (surf/?h.sphere.reg, ?h.orig)"
    )
    links.add_argument("--out-dir", required=True, help="the new subjects directory")
    links.set_defaults(func=run_subject_links)

    parcels = steps.add_parser("parcels", help="parcels.json and labelmaps of an fsaverage atlas")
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

    volume = steps.add_parser(
        "parcellation", help="labelled volume of an atlas on the output grid, with its colour table"
    )
    volume.add_argument("--volume", required=True, help="labelled volume of mri_aparc2aseg")
    volume.add_argument("--masks-dir", required=True, help="folder of mask_<tissue>.nii")
    volume.add_argument("--annot-dir", required=True, help="atlas files (atlas step)")
    volume.add_argument("--color-table", required=True, help="FreeSurferColorLUT.txt")
    volume.add_argument("--atlas", default="Schaefer17_600", help="atlas name")
    volume.add_argument("--out-dir", required=True, help="folder of parcellation_<atlas>.nii")
    volume.set_defaults(func=run_parcellation)

    deform = steps.add_parser(
        "deformations", help="y_ and iy_ (SPM format) from talairach.xfm and MNI305-to-MNI152"
    )
    deform.add_argument("--subject-dir", required=True, help="FreeSurfer subject directory")
    deform.add_argument("--masks-dir", required=True, help="folder of mask_<tissue>.nii")
    deform.add_argument("--y-out", required=True, help="y_ field (MNI152 to native)")
    deform.add_argument("--iy-out", required=True, help="iy_ field (native to MNI152)")
    deform.set_defaults(func=run_deformations)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
