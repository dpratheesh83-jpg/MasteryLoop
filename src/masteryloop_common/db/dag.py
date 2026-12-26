"""Curriculum DAG validation.

The skill graph must be acyclic: a cycle makes every skill in it permanently
unreachable, and it is exactly the kind of thing a well-meaning content author
creates on a Friday afternoon. Both an incremental edge check (used while
authoring) and a whole-graph assertion (used while seeding and verifying) are
provided. Node identifiers may be UUIDs or strings; edges are
``(prereq_id, skill_id)`` pairs.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable

import networkx as nx

Node = str | bytes | object


class DAGCycleError(ValueError):
    """Raised when an operation would introduce (or found) a cycle."""

    def __init__(self, message: str, cycle: list | None = None) -> None:
        super().__init__(message)
        self.cycle = cycle or []


def _adjacency(edges: Iterable[tuple[Node, Node]]) -> dict:
    graph: dict = defaultdict(set)
    for prereq, skill in edges:
        graph[prereq].add(skill)
    return graph


def find_cycle(edges: Iterable[tuple[Node, Node]]) -> list | None:
    """Return one cycle as a node list, or ``None`` if the graph is acyclic."""
    graph = _adjacency(edges)
    colour: dict = {}
    stack: list = []

    def visit(node) -> list | None:
        colour[node] = "grey"
        stack.append(node)
        for nxt in sorted(graph.get(node, ()), key=str):
            if colour.get(nxt) == "grey":
                return stack[stack.index(nxt) :] + [nxt]
            if colour.get(nxt) is None:
                found = visit(nxt)
                if found:
                    return found
        stack.pop()
        colour[node] = "black"
        return None

    for node in sorted(graph, key=str):
        if colour.get(node) is None:
            found = visit(node)
            if found:
                return found
    return None


def assert_graph_is_acyclic(edges: Iterable[tuple[Node, Node]]) -> None:
    """Raise :class:`DAGCycleError` if any cycle exists (self-loops included)."""
    edge_list = list(edges)
    for prereq, skill in edge_list:
        if prereq == skill:
            raise DAGCycleError(f"Self-loop detected on node {prereq}", cycle=[prereq, prereq])
    graph = nx.DiGraph()
    graph.add_edges_from(edge_list)
    try:
        cycle = nx.find_cycle(graph, orientation="original")
    except nx.NetworkXNoCycle:
        return
    nodes = [edge[0] for edge in cycle] + [cycle[0][0]]
    raise DAGCycleError(
        "Cycle detected in skill graph: " + " -> ".join(str(n) for n in nodes),
        cycle=nodes,
    )


def validate_dag_edge(
    existing_edges: Iterable[tuple[Node, Node]], prereq_id: Node, skill_id: Node
) -> None:
    """Validate that adding ``prereq_id -> skill_id`` introduces no cycle."""
    if prereq_id == skill_id:
        raise DAGCycleError(
            f"Self-loop detected: prerequisite cannot be the skill itself ({prereq_id}).",
            cycle=[prereq_id, prereq_id],
        )
    cycle = find_cycle(list(existing_edges) + [(prereq_id, skill_id)])
    if cycle:
        raise DAGCycleError(
            f"Adding edge ({prereq_id} -> {skill_id}) creates a cycle: "
            + " -> ".join(str(n) for n in cycle),
            cycle=cycle,
        )


def topological_order(nodes: Iterable[Node], edges: Iterable[tuple[Node, Node]]) -> list:
    """Kahn's algorithm; prerequisites appear before their dependents."""
    nodes = list(nodes)
    edge_list = list(edges)
    node_set = set(nodes)
    if any(prereq not in node_set or skill not in node_set for prereq, skill in edge_list):
        raise ValueError("every edge endpoint must be included in nodes")
    graph = _adjacency(edge_list)
    indegree = {node: 0 for node in nodes}
    for _prereq, skill in edge_list:
        indegree[skill] += 1
    queue = deque(sorted((n for n in nodes if indegree[n] == 0), key=str))
    order: list = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for nxt in sorted(graph.get(node, ()), key=str):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(order) != len(nodes):
        cycle = find_cycle(edge_list) or []
        raise DAGCycleError(
            "Cannot topologically sort cyclic graph: " + " -> ".join(str(n) for n in cycle),
            cycle=cycle,
        )
    return order


def get_topological_skill_order(skills: Iterable[Node], edges: Iterable[tuple[Node, Node]]) -> list:
    """Compatibility name for :func:`topological_order`."""
    return topological_order(skills, edges)


def depths(nodes: Iterable[Node], edges: Iterable[tuple[Node, Node]]) -> dict:
    """Longest-path depth of every node from a root (also proves acyclicity)."""
    nodes = list(nodes)
    edge_list = list(edges)
    order = topological_order(nodes, edge_list)
    parents: dict = defaultdict(list)
    for prereq, skill in edge_list:
        parents[skill].append(prereq)
    depth: dict = {}
    for node in order:
        depth[node] = 0 if not parents[node] else 1 + max(depth[p] for p in parents[node])
    return depth


def reachable_from(nodes: Iterable[Node], edges: Iterable[tuple[Node, Node]], start: Node) -> set:
    """All nodes reachable from ``start`` following prerequisite edges."""
    graph = _adjacency(edges)
    seen: set = set()
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in graph.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen
