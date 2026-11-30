"""Single-model training and its explicit checkpoint contract."""


if PLAN.training is not None:
    TRAINING = PLAN.training

    rule train_model:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["training"]),
        output:
            checkpoint=str(TRAINING.checkpoint),
            manifest=str(TRAINING.manifest),
            marker=str(TRAINING.done),
        threads:
            CPUS_PER_TASK
        resources:
            gpu=1
        log:
            str(RUN_ROOT / "logs/train_model.log")
        params:
            command=STEPS.gpu_step("train", source_root=True)
        shell:
            "{params.command} > {log:q} 2>&1"


    rule export_training_provenance:
        input:
            training=str(TRAINING.manifest),
            run_manifest=str(RUN.manifest),
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["training"]),
        output:
            str(TRAINING.provenance)
        params:
            model_root=str(TRAINING.model_root)
        log:
            str(RUN_ROOT / "logs/export_training_provenance.log")
        shell:
            "PYTHONPATH={SOURCE_ROOT:q} {HOST_PYTHON:q} "
            "-m scripts.analysis.query_run_provenance "
            "{params.model_root:q} --run-manifest {input.run_manifest:q} "
            "--output {output:q} --compact > {log:q} 2>&1"


    if TRAINING.evidence_record is not None:
        rule retain_training_evidence:
            input:
                provenance=str(TRAINING.provenance),
                training=str(TRAINING.manifest),
            output:
                str(TRAINING.evidence_record)
            log:
                str(RUN_ROOT / "logs/retain_training_evidence.log")
            params:
                command=STEPS.dvc_step(
                    "retain-training-evidence",
                    "--model-root",
                    STEPS.container_path(TRAINING.model_root),
                    mode="push",
                    promotion_root=str(TRAINING.evidence_root),
                )
            shell:
                "{params.command} > {log:q} 2>&1"
