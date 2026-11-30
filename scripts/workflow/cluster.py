"""The node shapes and QOS limits of the partitions that runs may use.

This module is the single source of the cluster facts that allocation
resolution and validation depend on. Read it, or print it with
``python -m scripts.workflow.cluster``, before you plan an allocation. The
shell scripts receive a resolved allocation in the dispatch request and do not
check these limits again.

The values come from the BSC user guides and from live ``sacctmgr show qos``
output (November 2026). QOS limits change; confirm them with ``bsc_queues``
before you rely on a limit that is close to a request.
"""

from __future__ import annotations

from dataclasses import dataclass

# Every run is charged to the project account and uses one node (ADR 0001).
ACCOUNT = "bsc08"


@dataclass(frozen=True)
class NodeShape:
    """The resources of one node that an allocation can request."""

    cpus: int
    gpus: int
    memory_gib: int

    @property
    def cpus_per_gpu(self) -> int:
        """Return the CPUs that go with each GPU; zero for a CPU-only node."""
        return self.cpus // self.gpus if self.gpus else 0


@dataclass(frozen=True)
class Qos:
    """The limits of one Slurm QOS for one job.

    ``max_gpus`` and ``max_cpus`` are ``None`` when the node shape is the only
    limit. ``max_jobs_per_user`` is ``None`` when the QOS has no practical
    per-user limit; it counts queued and running jobs together.
    """

    name: str
    max_runtime_minutes: int
    max_gpus: int | None = None
    max_cpus: int | None = None
    max_jobs_per_user: int | None = None


@dataclass(frozen=True)
class Partition:
    """One Slurm partition and the QOS that runs may use on it.

    ``workflow_kinds`` is ``None`` when every workflow kind may use the
    partition.
    """

    name: str
    cluster: str
    label: str
    node: NodeShape
    qos: tuple[Qos, ...]
    workflow_kinds: frozenset[str] | None = None

    @property
    def has_gpus(self) -> bool:
        return self.node.gpus > 0

    @property
    def qos_names(self) -> tuple[str, ...]:
        return tuple(qos.name for qos in self.qos)

    def get_qos(self, name: object) -> Qos:
        """Return the named QOS, or raise if runs may not use it here."""
        for qos in self.qos:
            if qos.name == name:
                return qos
        raise ValueError(
            f"Invalid {self.label} allocation: qos={name!r} "
            f"(expected {' or '.join(self.qos_names)})"
        )

    def allows_kind(self, kind: str) -> bool:
        return self.workflow_kinds is None or kind in self.workflow_kinds


ACC = Partition(
    name="acc",
    cluster="MN5",
    label="MN5 ACC",
    # Two 40-core Xeon 8460Y+ and four H100 64 GB.
    node=NodeShape(cpus=80, gpus=4, memory_gib=512),
    qos=(
        Qos("acc_bscls", max_runtime_minutes=48 * 60),
        # One queued or running job per user, shared by every session.
        Qos("acc_debug", max_runtime_minutes=120, max_jobs_per_user=1),
        # Runs on a login node; a 40-CPU ceiling gives two GPUs.
        Qos("acc_interactive", max_runtime_minutes=120, max_gpus=2, max_cpus=40),
    ),
)
GPP = Partition(
    name="gpp",
    cluster="MN5",
    label="MN5 single-node GPP",
    # Two 56-core Xeon 8480+; standard nodes.
    node=NodeShape(cpus=112, gpus=0, memory_gib=256),
    qos=(
        Qos("gp_bscls", max_runtime_minutes=48 * 60),
        Qos("gp_debug", max_runtime_minutes=120),
    ),
    workflow_kinds=frozenset({"preprocess"}),
)
NORD4_MAIN = Partition(
    name="main",
    cluster="Nord4",
    label="Nord4 single-node main",
    # Two 24-core Xeon 8160; about 94 GiB usable. Shares GPFS with MN5.
    node=NodeShape(cpus=48, gpus=0, memory_gib=96),
    qos=(
        Qos("bsc_ls", max_runtime_minutes=48 * 60),
        Qos("debug", max_runtime_minutes=120, max_jobs_per_user=1),
    ),
    workflow_kinds=frozenset({"preprocess"}),
)
PARTITIONS = {partition.name: partition for partition in (ACC, GPP, NORD4_MAIN)}
DEFAULT_PARTITION = ACC


def get_partition(name: object) -> Partition:
    """Return the named partition, or raise if runs may not use it."""
    if isinstance(name, str) and name in PARTITIONS:
        return PARTITIONS[name]
    raise ValueError(
        f"resources.allocation.partition must be one of "
        f"{', '.join(sorted(PARTITIONS))}: {name!r}"
    )


def describe() -> str:
    """Return the cluster facts as a Markdown table."""
    lines = [
        f"Account: {ACCOUNT}. Every run uses one node.",
        "",
        "| Partition | Cluster | Node CPUs | Node GPUs | CPUs per GPU | Memory GiB "
        "| QOS | Max runtime | Max GPUs | Max CPUs | Jobs per user | Kinds |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: "
        "| ---: | --- |",
    ]
    for partition in PARTITIONS.values():
        node = partition.node
        kinds = (
            "all"
            if partition.workflow_kinds is None
            else ", ".join(sorted(partition.workflow_kinds))
        )
        for qos in partition.qos:
            lines.append(
                f"| {partition.name} | {partition.cluster} | {node.cpus} "
                f"| {node.gpus} | {node.cpus_per_gpu or '-'} | {node.memory_gib} "
                f"| {qos.name} | {qos.max_runtime_minutes} min "
                f"| {_limit(qos.max_gpus)} | {_limit(qos.max_cpus)} "
                f"| {_limit(qos.max_jobs_per_user)} | {kinds} |"
            )
    return "\n".join(lines)


def _limit(value: int | None) -> str:
    return "-" if value is None else str(value)


if __name__ == "__main__":
    print(describe())
