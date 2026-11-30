"""Checkpoint evaluation with declared machine-readable evidence."""


if PLAN.evaluation is not None:
    rule evaluate_model:
        input:
            checkpoint=str(PLAN.evaluation.checkpoint),
            prerequisites=[str(path) for path in PLAN.evaluation.prerequisites],
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["evaluation"]),
        output:
            artifacts=[str(path) for path in PLAN.evaluation.artifacts],
            manifest=str(PLAN.evaluation.manifest),
            marker=str(PLAN.evaluation.done),
        threads:
            CPUS_PER_TASK
        resources:
            gpu=1
        log:
            str(RUN_ROOT / "logs/evaluate_model.log")
        params:
            command=STEPS.gpu_step(
                "evaluate",
                "--checkpoint",
                STEPS.container_path(PLAN.evaluation.checkpoint),
            )
        shell:
            "{params.command} > {log:q} 2>&1"
