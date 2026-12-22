rule recon_all:
    """FreeSurfer image: recon-all on the native T1."""
    input:
        t1=lambda wildcards: SAMPLES[wildcards.sample]["t1"],
    output:
        [os.path.join(SUBJECT, name) for name in RECON_FILES],
    log:
        os.path.join(LOG_DIR, "recon_all.log"),
    params:
        subjects_dir=lambda wildcards, output: os.path.dirname(
            os.path.dirname(os.path.dirname(output[0]))
        ),
    threads: config["threads"]
    container:
        FREESURFER_IMAGE
    shell:
        "recon-all -sd {params.subjects_dir} -s {wildcards.sample} -i {input.t1} -all"
        " -parallel -openmp {threads} > {log} 2>&1"


rule fsaverage_sphere:
    """FreeSurfer image: copy fsaverage's registered spheres out of the installation."""
    output:
        os.path.join(RESULTS_DIR, "fsaverage", "surf", "{hemisphere}.sphere.reg"),
    log:
        os.path.join(RESULTS_DIR, "logs", "fsaverage_sphere_{hemisphere}.log"),
    wildcard_constraints:
        hemisphere="lh|rh",
    container:
        FREESURFER_IMAGE
    shell:
        "cp $FREESURFER_HOME/subjects/fsaverage/surf/{wildcards.hemisphere}.sphere.reg"
        " {output} > {log} 2>&1"


rule grid:
    """Package image: native T1 on the output grid, boxes erased (input of SAMSEG)."""
    input:
        t1=lambda wildcards: SAMPLES[wildcards.sample]["t1"],
    output:
        os.path.join(WORK_DIR, "t1_grid.nii"),
    log:
        os.path.join(LOG_DIR, "grid.log"),
    params:
        cli=CLI,
        erase=erase_arguments,
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} grid --t1 {input.t1} --out {output} {params.erase} > {log} 2>&1"


rule samseg:
    """FreeSurfer image: SAMSEG on the T1 on the output grid, with the atlas of
    ``samseg_atlas``.

    The OpenMP and linear algebra thread counts are set to the rule's threads, so
    the segmentation does not depend on the executor's environment.
    """
    input:
        os.path.join(WORK_DIR, "t1_grid.nii"),
    output:
        os.path.join(WORK_DIR, "samseg", "seg.mgz"),
    log:
        os.path.join(LOG_DIR, "samseg.log"),
    params:
        folder=folder_of,
        atlas=samseg_atlas_argument(),
    threads: config["samseg_threads"]
    container:
        FREESURFER_IMAGE
    shell:
        "OMP_NUM_THREADS={threads} GOTO_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}"
        " MKL_NUM_THREADS={threads} VECLIB_MAXIMUM_THREADS={threads}"
        " NUMEXPR_NUM_THREADS={threads}"
        " run_samseg -i {input} -o {params.folder} --threads {threads}{params.atlas} > {log} 2>&1"


rule masks:
    """Package image: six tissue masks from aseg, ribbon and SAMSEG."""
    input:
        recon=[os.path.join(SUBJECT, name) for name in RECON_FILES],
        samseg=os.path.join(WORK_DIR, "samseg", "seg.mgz"),
        grid=os.path.join(WORK_DIR, "t1_grid.nii"),
    output:
        [os.path.join(SAMPLE_DIR, f"mask_{tissue}.nii") for tissue in TISSUES],
    log:
        os.path.join(LOG_DIR, "masks.log"),
    params:
        out_dir=folder_of,
        cli=CLI,
        subject=subject_dir,
        atlas=config["samseg_atlas"],
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} masks --subject-dir {params.subject} --samseg {input.samseg}"
        " --samseg-atlas {params.atlas} --grid {input.grid} --out-dir {params.out_dir}"
        " > {log} 2>&1"


rule surfaces:
    """Package image: scalp, reduced cortex and inflated cortex as OBJ files."""
    input:
        recon=[os.path.join(SUBJECT, name) for name in RECON_FILES],
        masks=[os.path.join(SAMPLE_DIR, f"mask_{tissue}.nii") for tissue in TISSUES],
    output:
        scalp=os.path.join(SAMPLE_DIR, "mask_scalp.obj"),
        brain=os.path.join(SAMPLE_DIR, "mask_brain.obj"),
        inflated=os.path.join(SAMPLE_DIR, "cortex_inflated.obj"),
        cortex=[os.path.join(SAMPLE_DIR, f"cortex_{name}.obj") for name in ("pial", "mid", "white")],
        subset=os.path.join(SAMPLE_DIR, "cortex_subset.json"),
    log:
        os.path.join(LOG_DIR, "surfaces.log"),
    params:
        masks_dir=lambda wildcards, input: os.path.dirname(input.masks[0]),
        out_dir=folder_of,
        cli=CLI,
        subject=subject_dir,
        brain_surface=config["brain_surface"],
        cortex_vertices=config["cortex_vertices"],
        num_scalp_vertices=config["num_scalp_vertices"],
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} surfaces --subject-dir {params.subject} --masks-dir {params.masks_dir}"
        " --out-dir {params.out_dir} --brain-surface {params.brain_surface}"
        " --cortex-vertices {params.cortex_vertices}"
        " --num-scalp-vertices {params.num_scalp_vertices} > {log} 2>&1"


rule atlas:
    """Package image: download the atlas annotations, checked by SHA256."""
    output:
        [
            os.path.join(ATLAS_DIR, f"{hemisphere}.Schaefer2018_600Parcels_17Networks_order.annot")
            for hemisphere in ("lh", "rh")
        ],
    log:
        os.path.join(RESULTS_DIR, "logs", "atlas.log"),
    params:
        cli=CLI,
        atlas=config["atlas"],
        out_dir=folder_of,
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} atlas --atlas {params.atlas} --out-dir {params.out_dir} > {log} 2>&1"


rule parcels:
    """Package image: parcels.json and labelmaps on the reduced cortex."""
    input:
        recon=[os.path.join(SUBJECT, name) for name in RECON_FILES],
        fsaverage=expand(
            os.path.join(RESULTS_DIR, "fsaverage", "surf", "{hemisphere}.sphere.reg"),
            hemisphere=("lh", "rh"),
        ),
        annots=rules.atlas.output,
        subset=os.path.join(SAMPLE_DIR, "cortex_subset.json"),
    output:
        parcels=os.path.join(SAMPLE_DIR, "parcels.json"),
        labelmaps=[os.path.join(SAMPLE_DIR, name) for name in LABELMAPS],
    log:
        os.path.join(LOG_DIR, "parcels.log"),
    params:
        cli=CLI,
        subject=subject_dir,
        fsaverage=lambda wildcards, input: os.path.dirname(os.path.dirname(input.fsaverage[0])),
        annot_dir=lambda wildcards, input: os.path.dirname(input.annots[0]),
        atlas=config["atlas"],
        out_dir=folder_of,
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} parcels --subject-dir {params.subject} --fsaverage-dir {params.fsaverage}"
        " --subset {input.subset} --annot-dir {params.annot_dir} --atlas {params.atlas}"
        " --out-dir {params.out_dir} > {log} 2>&1"


rule deformations:
    """Package image: SPM-format y_ and iy_ from talairach.xfm."""
    input:
        recon=[os.path.join(SUBJECT, name) for name in RECON_FILES],
        masks=[os.path.join(SAMPLE_DIR, f"mask_{tissue}.nii") for tissue in TISSUES],
    output:
        y=os.path.join(SAMPLE_DIR, "y_{sample}.nii"),
        iy=os.path.join(SAMPLE_DIR, "iy_{sample}.nii"),
    log:
        os.path.join(LOG_DIR, "deformations.log"),
    params:
        masks_dir=lambda wildcards, input: os.path.dirname(input.masks[0]),
        cli=CLI,
        subject=subject_dir,
    container:
        PACKAGE_IMAGE
    shell:
        "{params.cli} deformations --subject-dir {params.subject} --masks-dir {params.masks_dir}"
        " --y-out {output.y} --iy-out {output.iy} > {log} 2>&1"
