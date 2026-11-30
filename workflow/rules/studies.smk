"""Concurrent HPO and ablation study execution plus deterministic reduction."""


if WORKFLOW_KIND in {"hpo", "ablation"}:
    # Only initialization owns the journal as an output. Worker jobs mutate
    # this durable input and own a disposable completion receipt instead.
    rule initialize_study:
        output:
            str(PLAN.study_journal)
        shell:
            "touch {output:q}"


if WORKFLOW_KIND == "hpo":
    HPO = PLAN.hpo
    HPO_WORKERS = int(config["optuna"]["workers"])

    rule launch_optuna_workers:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["hpo"]),
            journal=str(HPO.journal),
        output:
            complete=str(HPO.workers_complete),
        threads:
            HPO_WORKERS * CPUS_PER_TASK
        resources:
            gpu=HPO_WORKERS
        log:
            str(RUN_ROOT / "logs/optuna-workers.log")
        params:
            command=STEPS.worker_launch(
                hpo_worker_arguments(config), workers=HPO_WORKERS, worker_group="hpo"
            )
        shell:
            "{params.command} > {log:q} 2>&1 && touch {output.complete:q}"


    rule select_best_trial:
        input:
            workers=str(HPO.workers_complete),
            journal=str(HPO.journal),
            manifest=str(RUN.manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["selection"]),
        output:
            summary=str(HPO.study_summary),
            best_config=str(HPO.best_config),
            checkpoint=str(HPO.best_model),
            selection=str(HPO.selection),
        log:
            str(RUN_ROOT / "logs/select_best_trial.log")
        params:
            command=STEPS.cpu_step(
                "select-best", "--journal", STEPS.container_path(HPO.journal)
            )
        shell:
            "{params.command} > {log:q} 2>&1"

elif WORKFLOW_KIND == "ablation":
    ABLATION = PLAN.ablation.study()
    ABLATION_WORKERS = int(config["ablation"]["workers"])

    rule launch_ablation_workers:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["ablation"]),
            journal=str(ABLATION.journal),
        output:
            complete=str(ABLATION.workers_done),
        threads:
            ABLATION_WORKERS * CPUS_PER_TASK
        resources:
            gpu=ABLATION_WORKERS
        log:
            str(RUN_ROOT / "logs/ablation-workers.log")
        params:
            command=STEPS.worker_launch(
                ablation_worker_arguments(config),
                workers=ABLATION_WORKERS,
                worker_group="ablation",
            )
        shell:
            "{params.command} > {log:q} 2>&1 && touch {output.complete:q}"


    rule finalize_ablation:
        input:
            workers=str(ABLATION.workers_done),
            journal=str(ABLATION.journal),
            manifest=str(RUN.manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["ablation"]),
        output:
            required=[str(path) for path in ABLATION.required],
            manifest=str(ABLATION.manifest),
            marker=str(ABLATION.done),
        log:
            str(RUN_ROOT / "logs/finalize_ablation.log")
        params:
            command=STEPS.cpu_step(
                "finalize-ablation",
                "--journal",
                STEPS.container_path(ABLATION.journal),
                stage_data=True,
                input_paths=(
                    (str(config["ablation"]["reuse_evidence_dir"]),)
                    if config["ablation"].get("reuse_evidence_dir") is not None
                    else ()
                ),
            )
        shell:
            "{params.command} > {log:q} 2>&1"

elif WORKFLOW_KIND == "ablation_suite":
    SUITE = PLAN.ablation
    SUITE_NAMES = [study.name for study in SUITE.studies]
    # The wildcard patterns of one suite study.
    SUITE_STUDY = ablation_study_paths(RUN_ROOT, "{study}", suite=True)

    def suite_previous_manifest(name):
        index = SUITE_NAMES.index(name)
        if index == 0:
            return []
        return [str(SUITE.studies[index - 1].manifest)]

    def suite_worker_arguments(name):
        study = next(
            options
            for options in config["ablation_suite"]["studies"]
            if options["study_name"] == name
        )
        options = {**study, "timeout_s": config["ablation_suite"]["timeout_s"]}
        return ablation_worker_arguments(config, options)

    rule initialize_suite_study:
        output:
            str(SUITE_STUDY.journal)
        wildcard_constraints:
            study="|".join(SUITE_NAMES)
        shell:
            "touch {output:q}"


    rule launch_suite_study_workers:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["ablation"]),
            journal=str(SUITE_STUDY.journal),
            previous=lambda wildcards: suite_previous_manifest(wildcards.study),
        output:
            str(SUITE_STUDY.workers_done)
        wildcard_constraints:
            study="|".join(SUITE_NAMES)
        threads:
            ABLATION_SUITE_WORKERS * CPUS_PER_TASK
        resources:
            gpu=ABLATION_SUITE_WORKERS
        log:
            str(RUN_ROOT / "logs/ablation-suite-{study}-workers.log")
        params:
            command=lambda wildcards: STEPS.worker_launch(
                suite_worker_arguments(wildcards.study),
                workers=ABLATION_SUITE_WORKERS,
                worker_group=f"ablation_{wildcards.study}",
            )
        shell:
            "{params.command} > {log:q} 2>&1 && touch {output:q}"


    rule finalize_suite_study:
        input:
            workers=str(SUITE_STUDY.workers_done),
            journal=str(SUITE_STUDY.journal),
            manifest=str(RUN.manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["ablation"]),
        output:
            manifest=str(SUITE_STUDY.manifest),
            marker=str(SUITE_STUDY.done),
        wildcard_constraints:
            study="|".join(SUITE_NAMES)
        log:
            str(RUN_ROOT / "logs/ablation-suite-{study}-finalize.log")
        params:
            command=lambda wildcards: STEPS.cpu_step(
                "finalize-ablation",
                "--journal",
                STEPS.container_path(SUITE.study(wildcards.study).journal),
                "--study-name",
                wildcards.study,
                stage_data=True,
            )
        shell:
            "{params.command} > {log:q} 2>&1"


    rule finalize_ablation_suite:
        input:
            [str(study.manifest) for study in SUITE.studies]
        output:
            str(SUITE.suite_manifest)
        log:
            str(RUN_ROOT / "logs/finalize-ablation-suite.log")
        shell:
            "PYTHONPATH={SOURCE_ROOT:q} {HOST_PYTHON:q} -m scripts.workflow.run_support "
            "finalize-ablation-suite --config {RUN.config:q} --run-root {RUN_ROOT:q} "
            "> {log:q} 2>&1"

elif WORKFLOW_KIND == "crossval":
    CROSSVAL = PLAN.crossval
    # The wildcard patterns of one fold.
    FOLD = CROSSVAL.fold("{fold}")

    rule train_crossval_fold:
        input:
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["crossval"]),
        output:
            checkpoint=str(FOLD.training.checkpoint),
            training=str(FOLD.training.manifest),
            config=str(FOLD.config),
            manifest=str(FOLD.training_fold_manifest),
        wildcard_constraints:
            fold="|".join(CROSSVAL.fold_ids)
        threads:
            CPUS_PER_TASK
        resources:
            gpu=1
        log:
            str(RUN_ROOT / "logs/crossval-training-{fold}.log")
        params:
            command=lambda wildcards: STEPS.gpu_step(
                "crossval-train-fold", "--fold", wildcards.fold, source_root=True
            )
        shell:
            "{params.command} > {log:q} 2>&1"


    rule evaluate_crossval_fold:
        input:
            checkpoint=str(FOLD.training.checkpoint),
            training=str(FOLD.training.manifest),
            config=str(FOLD.config),
            manifest=str(FOLD.training_fold_manifest),
            data=str(RUN.data_manifest),
            dependencies=str(DEPENDENCY_CONTRACTS["evaluation"]),
        output:
            artifacts=[str(path) for path in FOLD.evaluation.artifacts],
            evaluation=str(FOLD.evaluation.manifest),
            manifest=str(FOLD.fold_manifest),
        wildcard_constraints:
            fold="|".join(CROSSVAL.fold_ids)
        threads:
            CPUS_PER_TASK
        resources:
            gpu=1
        log:
            str(RUN_ROOT / "logs/crossval-evaluation-{fold}.log")
        params:
            command=lambda wildcards: STEPS.gpu_step(
                "crossval-evaluate-fold", "--fold", wildcards.fold
            )
        shell:
            "{params.command} > {log:q} 2>&1"


    rule finalize_crossval:
        input:
            manifests=[
                str(CROSSVAL.fold(fold).fold_manifest) for fold in CROSSVAL.fold_ids
            ],
            evaluations=[
                str(CROSSVAL.fold(fold).evaluation.manifest)
                for fold in CROSSVAL.fold_ids
            ],
            artifacts=[
                str(path)
                for fold in CROSSVAL.fold_ids
                for path in CROSSVAL.fold(fold).evaluation.artifacts
            ],
            dependencies=str(DEPENDENCY_CONTRACTS["evaluation"]),
        output:
            fold_metrics=str(CROSSVAL.fold_metrics),
            aggregate_metrics=str(CROSSVAL.aggregate_metrics),
            manifest=str(CROSSVAL.manifest),
            marker=str(CROSSVAL.done),
        log:
            str(RUN_ROOT / "logs/finalize_crossval.log")
        params:
            command=STEPS.cpu_step("finalize-crossval")
        shell:
            "{params.command} > {log:q} 2>&1"
