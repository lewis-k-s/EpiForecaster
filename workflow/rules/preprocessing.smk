"""Immutable preprocessing and DVC publication for raw inputs."""


if WORKFLOW_KIND == "preprocess":
    rule preprocess_dataset:
        input:
            data=str(DATA_MANIFEST),
            dependencies=str(DEPENDENCY_CONTRACTS["preprocessing"]),
        output:
            dataset=str(PREPROCESSING_DATASET),
            config=str(PREPROCESSING_EFFECTIVE_CONFIG),
            qa=str(PREPROCESSING_QA),
            marker=str(PREPROCESSING_DONE),
        threads:
            CPUS_PER_TASK
        log:
            str(RUN_ROOT / "logs/preprocess_dataset.log")
        params:
            command=STEPS.cpu_step("preprocess", source_root=True, stage_data=True)
        shell:
            "{params.command} > {log:q} 2>&1"


    rule publish_preprocessed:
        input:
            dataset=str(PREPROCESSING_DATASET),
            marker=str(PREPROCESSING_DONE),
            qa=str(PREPROCESSING_QA),
        output:
            pointer=str(PREPROCESSING_POINTER),
            receipt=str(PREPROCESSING_RECEIPT),
            marker=str(PREPROCESSING_PUBLISHED),
        log:
            str(RUN_ROOT / "logs/publish_preprocessed.log")
        params:
            command=STEPS.dvc_step(
                "publish-preprocessed",
                mode="push",
                promotion_root=str(PREPROCESSING_ROOT),
            )
        shell:
            "{params.command} > {log:q} 2>&1"
