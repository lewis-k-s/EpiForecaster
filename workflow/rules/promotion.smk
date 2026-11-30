"""HPO promotion and post-promotion checkpoint cleanup."""


if PLAN.hpo is not None:
    rule promote_best_model:
        input:
            selection=str(PLAN.hpo.selection),
            evaluation=str(PLAN.evaluation.manifest),
            evaluation_artifacts=[str(path) for path in PLAN.evaluation.artifacts],
            manifest=str(RUN.manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["promotion"]),
        output:
            str(PLAN.hpo.promoted)
        log:
            str(RUN_ROOT / "logs/promote_best_model.log")
        params:
            command=STEPS.dvc_step(
                "promote", mode="push", promotion_root=str(config["promotion"]["root"])
            )
        shell:
            "{params.command} > {log:q} 2>&1"

    rule cleanup_losing_checkpoints:
        input:
            promoted=str(PLAN.hpo.promoted),
            selection=str(PLAN.hpo.selection),
        output:
            str(PLAN.hpo.checkpoints_cleaned)
        log:
            str(RUN_ROOT / "logs/cleanup_losing_checkpoints.log")
        params:
            command=STEPS.cpu_step("cleanup-study")
        shell:
            "{params.command} > {log:q} 2>&1"
