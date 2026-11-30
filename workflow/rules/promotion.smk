"""HPO promotion and post-promotion checkpoint cleanup."""


if WORKFLOW_KIND == "hpo":
    rule promote_best_model:
        input:
            selection=str(SELECTION),
            evaluation=str(EVALUATION_MANIFEST),
            evaluation_artifacts=EVALUATION_ARTIFACTS,
            manifest=str(MANIFEST),
            dependencies=str(DEPENDENCY_CONTRACTS["promotion"]),
        output:
            str(PROMOTED)
        log:
            str(RUN_ROOT / "logs/promote_best_model.log")
        params:
            command=STEPS.dvc_step(
                "promote", mode="push", promotion_root=PROMOTION_ROOT
            )
        shell:
            "{params.command} > {log:q} 2>&1"

    rule cleanup_losing_checkpoints:
        input:
            promoted=str(PROMOTED),
            selection=str(SELECTION),
        output:
            str(CHECKPOINTS_CLEANED)
        log:
            str(RUN_ROOT / "logs/cleanup_losing_checkpoints.log")
        params:
            command=STEPS.cpu_step("cleanup-study")
        shell:
            "{params.command} > {log:q} 2>&1"
