"""Cluster facts: the node shapes and QOS limits that allocations depend on."""

import pytest

from scripts.workflow import cluster


def test_every_run_uses_the_project_account() -> None:
    assert cluster.ACCOUNT == "bsc08"


@pytest.mark.parametrize(
    ("name", "cpus", "gpus", "cpus_per_gpu"),
    [("acc", 80, 4, 20), ("gpp", 112, 0, 0), ("main", 48, 0, 0)],
)
def test_partition_node_shape(
    name: str, cpus: int, gpus: int, cpus_per_gpu: int
) -> None:
    node = cluster.get_partition(name).node

    assert (node.cpus, node.gpus, node.cpus_per_gpu) == (cpus, gpus, cpus_per_gpu)


def test_default_partition_is_acc() -> None:
    assert cluster.DEFAULT_PARTITION is cluster.ACC
    assert cluster.ACC.has_gpus
    assert not cluster.GPP.has_gpus


@pytest.mark.parametrize(
    ("partition", "qos", "minutes"),
    [
        ("acc", "acc_bscls", 2880),
        ("acc", "acc_debug", 120),
        ("acc", "acc_interactive", 120),
        ("gpp", "gp_bscls", 2880),
        ("gpp", "gp_debug", 120),
        ("main", "bsc_ls", 2880),
        ("main", "debug", 120),
    ],
)
def test_qos_runtime_limit(partition: str, qos: str, minutes: int) -> None:
    limits = cluster.get_partition(partition).get_qos(qos)

    assert limits.max_runtime_minutes == minutes


def test_acc_interactive_is_capped_below_one_node() -> None:
    limits = cluster.ACC.get_qos("acc_interactive")

    assert limits.max_cpus == 40
    assert limits.max_gpus == limits.max_cpus // cluster.ACC.node.cpus_per_gpu


def test_qos_of_another_partition_is_rejected() -> None:
    with pytest.raises(ValueError, match="qos='acc_debug'"):
        cluster.GPP.get_qos("acc_debug")


def test_unknown_partition_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be one of acc, gpp, main: 'gpu'"):
        cluster.get_partition("gpu")


def test_cpu_partitions_are_preprocessing_only() -> None:
    assert cluster.ACC.allows_kind("hpo")
    assert cluster.GPP.allows_kind("preprocess")
    assert not cluster.GPP.allows_kind("train")
    assert not cluster.NORD4_MAIN.allows_kind("crossval")


def test_describe_lists_every_qos() -> None:
    table = cluster.describe()

    for partition in cluster.PARTITIONS.values():
        for qos in partition.qos_names:
            assert f"| {partition.name} | {partition.cluster} |" in table
            assert f"| {qos} |" in table
