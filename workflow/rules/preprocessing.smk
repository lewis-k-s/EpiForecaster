"""Immutable preprocessing and DVC promotion for raw inputs."""


if PLAN.preprocessing is not None:
    PREPROCESSING = PLAN.preprocessing

    rule preprocess_dataset:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["preprocessing"]),
        output:
            dataset=str(PREPROCESSING.dataset),
            config=str(PREPROCESSING.effective_config),
            qa=str(PREPROCESSING.qa),
            marker=str(PREPROCESSING.done),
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
            dataset=str(PREPROCESSING.dataset),
            marker=str(PREPROCESSING.done),
            qa=str(PREPROCESSING.qa),
        output:
            pointer=str(PREPROCESSING.pointer),
            receipt=str(PREPROCESSING.receipt),
            marker=str(PREPROCESSING.promoted),
        log:
            str(RUN_ROOT / "logs/publish_preprocessed.log")
        params:
            command=STEPS.dvc_step(
                "publish-preprocessed",
                mode="push",
                promotion_root=str(PREPROCESSING.root),
            )
        shell:
            "{params.command} > {log:q} 2>&1"
