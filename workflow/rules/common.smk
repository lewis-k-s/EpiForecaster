"""Run preparation, dependency contracts, and the DVC data boundary."""


rule prepare_run:
    input:
        config=str(RUN.config),
        inventory=str(RUN.source_file_list),
        dispatch=str(RUN.dispatch_request),
        published=str(RUN.bundle_ready),
        dvc=DVC_POINTERS,
    output:
        PREPARE_OUTPUTS
    log:
        str(RUN_ROOT / "logs/prepare_run.log")
    shell:
        "PYTHONPATH={SOURCE_ROOT:q} {HOST_PYTHON:q} "
        "-m scripts.workflow.run_support prepare "
        "--config {input.config:q} --source-root {SOURCE_ROOT:q} "
        "--run-root {RUN_ROOT:q} > {log:q} 2>&1"


rule dependency_contract:
    input:
        prepared=str(RUN.prepared),
        config=str(RUN.config),
        source=lambda wildcards: STAGE_SOURCES[wildcards.stage],
    output:
        str(RUN.dependencies / "{stage}.json")
    params:
        command=lambda wildcards: dependency_command(wildcards.stage),
        source_fingerprint=lambda wildcards: STAGE_FINGERPRINTS[wildcards.stage],
    log:
        str(RUN_ROOT / "logs/dependencies-{stage}.log")
    wildcard_constraints:
        stage="|".join(PLAN.stages)
    shell:
        "{params.command} > {log:q} 2>&1"


rule stage_data:
    input:
        prepared=str(RUN.prepared),
        dependencies=str(DEPENDENCY_CONTRACTS["data"]),
        dvc=DVC_POINTERS,
    output:
        manifest=str(RUN.data_manifest),
        marker=str(RUN.data_staged),
    threads:
        1
    log:
        str(RUN_ROOT / "logs/stage_data.log")
    params:
        command=STEPS.dvc_step(
            "stage-data", mode="pull", source_root=True, cpus=1
        )
    shell:
        "{params.command} > {log:q} 2>&1"


rule complete_workflow:
    input:
        terminal=str(PLAN.terminal)
    output:
        str(RUN.workflow_complete)
    log:
        str(RUN_ROOT / "logs/complete_workflow.log")
    shell:
        "PYTHONPATH={SOURCE_ROOT:q} {HOST_PYTHON:q} "
        "-m scripts.workflow.run_support complete "
        "--config {RUN.config:q} --run-root {RUN_ROOT:q} "
        "--terminal-artifact {input.terminal:q} > {log:q} 2>&1"
