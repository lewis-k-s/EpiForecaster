"""Checkpoint evaluation with declared machine-readable evidence."""


if WORKFLOW_KIND in {"train", "evaluate", "hpo"}:
    rule evaluate_model:
        input:
            checkpoint=str(EVALUATION_CHECKPOINT),
            prerequisites=EVALUATION_PREREQUISITES,
            data=str(DATA_MANIFEST),
            dependencies=str(DEPENDENCY_CONTRACTS["evaluation"]),
        output:
            artifacts=EVALUATION_ARTIFACTS,
            manifest=str(EVALUATION_MANIFEST),
            marker=str(EVALUATION_DONE),
        threads:
            CPUS_PER_TASK
        resources:
            gpu=1
        log:
            str(RUN_ROOT / "logs/evaluate_model.log")
        params:
            command=STEPS.gpu_step(
                "evaluate", "--checkpoint", EVALUATION_CONTAINER_CHECKPOINT
            )
        shell:
            "{params.command} > {log:q} 2>&1"
