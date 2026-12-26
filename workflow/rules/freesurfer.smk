# Rules of the FreeSurfer pipeline. FreeSurfer programs run in the official
# FreeSurfer image, the Python steps in the package image (see run()).


rule version_check:
    """FreeSurfer image: stop unless it is FreeSurfer 8.2.0 or later (8.1.0 ignores
    run_samseg --atlas); writes the build stamp."""
    output:
        VERSION_FILE,
    log:
        f"{SHARED_DIR}/logs/version_check.log",
    shell:
        run(
            "freesurfer",
            r'stamp=$(cat "$FREESURFER_HOME/build-stamp.txt"); '
            r'version=$(echo "$stamp" | grep -oE "[0-9]+\.[0-9]+\.[0-9]+" | head -n 1); '
            r'lowest=$(printf "%s\n%s\n" 8.2.0 "$version" | sort -V | head -n 1); '
            r'if [ -z "$version" ] || [ "$lowest" != 8.2.0 ]; then '
            r'echo "FreeSurfer $version ($stamp): this workflow needs 8.2.0 or later'
            r' (8.1.0 ignores run_samseg --atlas)."; exit 1; fi; '
            r'echo "$stamp" > {output}',
        ) + " || (cat {log} >&2; exit 1)"


rule recon_all:
    """FreeSurfer image: recon-all on the input T1 (with a T2: -T2 -T2pial).

    A finished subject directory (scripts/recon-all.done) is used as it is; one
    without that file is resumed; none is created from the T1.
    """
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        t2=lambda wildcards: (
            [f"{RESULTS_DIR}/{wildcards.sample}/T2_{wildcards.sample}.nii"]
            if has_t2(wildcards.sample)
            else []
        ),
        version=VERSION_FILE,
    output:
        RECON_ALL_DONE,
    log:
        f"{LOG_DIR}/recon_all.log",
    params:
        subject=subject_dir,
        new_t2=lambda wildcards, input: f" -T2 {input.t2[0]} -T2pial" if input.t2 else "",
        resume_t2=lambda wildcards, input: " -T2pial" if input.t2 else "",
    threads: THREADS
    resources:
        mem_mb=RECON_ALL_MEM_MB,
    shell:
        run(
            "freesurfer",
            "set -e; "
            "if [ -e {params.subject}/scripts/recon-all.done ]; then "
            "echo recon-all finished before: {params.subject} is used as it is; "
            "elif [ -e {params.subject} ]; then "
            f"recon-all -sd {SUBJECTS_DIR} -s {{wildcards.sample}} -all{{params.resume_t2}}"
            " -parallel -openmp {threads}; "
            f"else recon-all -sd {SUBJECTS_DIR} -s {{wildcards.sample}} -i {{input.t1}}"
            "{params.new_t2} -all -parallel -openmp {threads}; fi; "
            "date > {output}",
        )


rule samseg:
    """FreeSurfer image: SAMSEG on the input T1, with the atlas of samseg_atlas.

    The OpenMP and linear algebra thread counts are set to the rule's threads, so
    the segmentation does not depend on the executor's environment.
    """
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        version=VERSION_FILE,
    output:
        SAMSEG,
    log:
        f"{LOG_DIR}/samseg.log",
    params:
        folder=folder_of,
        atlas=samseg_atlas_argument(),
    threads: config["samseg_threads"]
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "freesurfer",
            "export OMP_NUM_THREADS={threads} GOTO_NUM_THREADS={threads}"
            " OPENBLAS_NUM_THREADS={threads} MKL_NUM_THREADS={threads}"
            " VECLIB_MAXIMUM_THREADS={threads} NUMEXPR_NUM_THREADS={threads}; "
            "run_samseg -i {input.t1} -o {params.folder} --threads {threads}{params.atlas}",
        )


rule color_table:
    """FreeSurfer image: FreeSurfer's colour table."""
    input:
        VERSION_FILE,
    output:
        COLOR_TABLE,
    log:
        f"{SHARED_DIR}/logs/color_table.log",
    shell:
        run("freesurfer", "cp $FREESURFER_HOME/FreeSurferColorLUT.txt {output}")


rule atlas:
    """Package image: the atlas annotations, from the image or downloaded, checked by SHA256."""
    output:
        [f"{ATLAS_DIR}/{hemisphere}.{ATLAS_FILE_NAME}" for hemisphere in HEMISPHERES],
    log:
        f"{SHARED_DIR}/logs/atlas.log",
    params:
        out_dir=folder_of,
    shell:
        run("package", f"{CLI} atlas --atlas {ATLAS} --out-dir {{params.out_dir}}")


rule surf2surf:
    """FreeSurfer image: the atlas annotation mapped from fsaverage onto the subject
    (each subject vertex takes the label of the nearest fsaverage vertex on the
    registered spheres), written outside the subject directory."""
    input:
        recon=RECON_ALL_DONE,
        annot=f"{ATLAS_DIR}/{{hemisphere}}.{ATLAS_FILE_NAME}",
        version=VERSION_FILE,
    output:
        SUBJECT_ANNOT,
    log:
        f"{LOG_DIR}/surf2surf_{{hemisphere}}.{ATLAS}.log",
    shell:
        run(
            "freesurfer",
            f"if [ ! -e {SUBJECTS_DIR}/fsaverage/surf/{{wildcards.hemisphere}}.sphere.reg ]; then"
            f" echo fsaverage is missing in {SUBJECTS_DIR}: recon-all -all links it there; exit 1;"
            " fi; "
            f"mri_surf2surf --sd {SUBJECTS_DIR} --srcsubject fsaverage"
            " --trgsubject {wildcards.sample} --hemi {wildcards.hemisphere}"
            " --sval-annot {input.annot} --tval {output}",
        )


rule ribbon_cortex:
    """Package image: a copy of aseg.mgz with ribbon.mgz's cortex (3, 42) where aseg
    says CSF outside the brain (24), written outside the subject directory."""
    input:
        recon=RECON_ALL_DONE,
    output:
        ASEG_RIBBON_CORTEX,
    log:
        f"{LOG_DIR}/ribbon_cortex.log",
    params:
        subject=subject_dir,
    shell:
        run(
            "package",
            f"{CLI} ribbon-cortex --aseg {{params.subject}}/mri/aseg.mgz"
            " --ribbon {params.subject}/mri/ribbon.mgz --out {output}",
        )


rule surf2volseg:
    """FreeSurfer image: aseg with the atlas parcels on the conformed grid, by the
    call that makes recon-all's aparc+aseg.mgz, with the atlas annotations and the
    aseg of ribbon_cortex."""
    input:
        recon=RECON_ALL_DONE,
        aseg=ASEG_RIBBON_CORTEX,
        annots=expand(SUBJECT_ANNOT, hemisphere=HEMISPHERES, allow_missing=True),
        version=VERSION_FILE,
    output:
        SURF2VOLSEG,
    log:
        f"{LOG_DIR}/surf2volseg.{ATLAS}.log",
    params:
        subject=subject_dir,
    threads: THREADS
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "freesurfer",
            "s={params.subject}; "
            "mri_surf2volseg --o {output} --label-cortex --i {input.aseg} --threads {threads}"
            " --lh-annot {input.annots[0]} 1000 --lh-cortex-mask $s/label/lh.cortex.label"
            " --lh-white $s/surf/lh.white --lh-pial $s/surf/lh.pial"
            " --rh-annot {input.annots[1]} 2000 --rh-cortex-mask $s/label/rh.cortex.label"
            " --rh-white $s/surf/rh.white --rh-pial $s/surf/rh.pial",
        )


rule medial_wall:
    """Package image: the medial-wall code of the hemisphere (1000, 2000) where the
    input of mri_surf2volseg says cortex and its output 0."""
    input:
        aseg=ASEG_RIBBON_CORTEX,
        labels=SURF2VOLSEG,
    output:
        LABELS_CONFORMED,
    log:
        f"{LOG_DIR}/medial_wall.{ATLAS}.log",
    shell:
        run(
            "package",
            f"{CLI} medial-wall --cortex-input {{input.aseg}} --labels {{input.labels}}"
            " --out {output}",
        )


rule transfer:
    """Package image: the labelled volume moved from the conformed grid onto the grid
    of the input T1, the tissue of each voxel first, then its label among the labels
    of that tissue (trilinear votes, cubic B-spline vote at ties)."""
    input:
        labels=LABELS_CONFORMED,
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        annots=rules.atlas.output,
    output:
        LABELS,
    log:
        f"{LOG_DIR}/transfer.{ATLAS}.log",
    params:
        annot_dir=lambda wildcards, input: os.path.dirname(input.annots[0]),
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "package",
            f"{CLI} transfer --labels {{input.labels}} --image {{input.t1}}"
            f" --annot-dir {{params.annot_dir}} --atlas {ATLAS} --out {{output}}",
        )


rule masks:
    """Package image: six tissue masks from the labelled volume and SAMSEG, and the
    labelled volume inside the gray and white masks with its colour table."""
    input:
        t1=f"{SAMPLE_DIR}/{{sample}}.nii",
        labels=LABELS,
        samseg=SAMSEG,
        annots=rules.atlas.output,
        color_table=COLOR_TABLE,
    output:
        masks=[f"{SEG_DIR}/mask_{tissue}.nii" for tissue in TISSUES],
        labelled=[f"{SEG_DIR}/parcellation_{ATLAS}.nii", f"{SEG_DIR}/parcellation_{ATLAS}_lut.txt"],
    log:
        f"{LOG_DIR}/masks.log",
    params:
        out_dir=folder_of,
        annot_dir=lambda wildcards, input: os.path.dirname(input.annots[0]),
        samseg_atlas=config["samseg_atlas"],
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "package",
            f"{CLI} masks --image {{input.t1}} --labels {{input.labels}}"
            " --samseg {input.samseg} --samseg-atlas {params.samseg_atlas}"
            f" --annot-dir {{params.annot_dir}} --atlas {ATLAS}"
            " --color-table {input.color_table} --out-dir {params.out_dir}",
        )


rule surfaces:
    """Package image: scalp, reduced cortex and inflated cortex as OBJ files."""
    input:
        recon=RECON_ALL_DONE,
        masks=[f"{SEG_DIR}/mask_{tissue}.nii" for tissue in TISSUES],
    output:
        scalp=f"{SEG_DIR}/mask_scalp.obj",
        brain=f"{SEG_DIR}/mask_brain.obj",
        inflated=f"{SEG_DIR}/cortex_inflated.obj",
        cortex=[f"{SEG_DIR}/cortex_{name}.obj" for name in ("pial", "mid", "white")],
        subset=CORTEX_SUBSET,
    log:
        f"{LOG_DIR}/surfaces.log",
    params:
        masks_dir=lambda wildcards, input: os.path.dirname(input.masks[0]),
        out_dir=folder_of,
        subject=subject_dir,
        brain_surface=config["brain_surface"],
        cortex_vertices=config["cortex_vertices"],
        num_scalp_vertices=config["num_scalp_vertices"],
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "package",
            f"{CLI} surfaces --subject-dir {{params.subject}} --masks-dir {{params.masks_dir}}"
            " --out-dir {params.out_dir} --subset-out {output.subset}"
            " --brain-surface {params.brain_surface}"
            " --cortex-vertices {params.cortex_vertices}"
            " --num-scalp-vertices {params.num_scalp_vertices}",
        )


rule parcels:
    """Package image: parcels.json on the reduced cortex, from the subject annotation."""
    input:
        subject_annots=expand(SUBJECT_ANNOT, hemisphere=HEMISPHERES, allow_missing=True),
        annots=rules.atlas.output,
        subset=CORTEX_SUBSET,
    output:
        f"{SEG_DIR}/parcels.json",
    log:
        f"{LOG_DIR}/parcels.log",
    params:
        subject_annot_dir=lambda wildcards, input: os.path.dirname(input.subject_annots[0]),
        annot_dir=lambda wildcards, input: os.path.dirname(input.annots[0]),
        out_dir=folder_of,
    shell:
        run(
            "package",
            f"{CLI} parcels --subject-annot-dir {{params.subject_annot_dir}}"
            " --subset {input.subset} --annot-dir {params.annot_dir}"
            f" --atlas {ATLAS} --out-dir {{params.out_dir}}",
        )


rule mni152_warps:
    """FreeSurfer image: recon-all's SynthMorph warps to MNI152 as RAS displacement fields."""
    input:
        recon=RECON_ALL_DONE,
        version=VERSION_FILE,
    output:
        warp=temp(WARPS["warp"]),
        inverse_warp=temp(WARPS["inverse_warp"]),
    log:
        f"{LOG_DIR}/mni152_warps.log",
    params:
        warp=lambda wildcards: f"{subject_dir(wildcards)}/{SYNTHMORPH_DIR}/warp.to.mni152.1.0mm.1.0mm",
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "freesurfer",
            "if [ ! -e {params.warp}.nii.gz ]; then"
            " echo no SynthMorph warp {params.warp}.nii.gz: use mni_registration talairach;"
            " exit 1; fi; "
            "mri_warp_convert --infswarp {params.warp}.nii.gz --outras {output.warp} && "
            "mri_warp_convert --infswarp {params.warp}.inv.nii.gz --outras {output.inverse_warp}",
        )


rule deformations:
    """Package image: SPM-format y_ and iy_ of the registration mni_registration."""
    input:
        unpack(deformation_inputs),
        masks=[f"{SEG_DIR}/mask_{tissue}.nii" for tissue in TISSUES],
    output:
        y=f"{SEG_DIR}/y_{{sample}}.nii",
        iy=f"{SEG_DIR}/iy_{{sample}}.nii",
    log:
        f"{LOG_DIR}/deformations.log",
    params:
        masks_dir=lambda wildcards, input: os.path.dirname(input.masks[0]),
        registration=MNI_REGISTRATION,
        sources=deformation_arguments,
    resources:
        mem_mb=MEM_MB,
    shell:
        run(
            "package",
            f"{CLI} deformations --registration {{params.registration}} {{params.sources}}"
            " --masks-dir {params.masks_dir} --y-out {output.y} --iy-out {output.iy}",
        )


rule segmentation_json:
    """Package image: segmentation.json (format version, pipeline and its version,
    FreeSurfer version of the subject directory, SAMSEG atlas, MNI152 registration
    and template space)."""
    input:
        recon=RECON_ALL_DONE,
    output:
        f"{SEG_DIR}/segmentation.json",
    log:
        f"{LOG_DIR}/segmentation_json.log",
    params:
        subject=subject_dir,
        samseg_atlas=config["samseg_atlas"],
    shell:
        run(
            "package",
            f"{CLI} segmentation-json --subject-dir {{params.subject}}"
            " --samseg-atlas {params.samseg_atlas}"
            f" --mni-registration {MNI_REGISTRATION} --out {{output}}",
        )
