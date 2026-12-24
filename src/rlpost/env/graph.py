"""10-node strictly symmetric graph topology for 2v2 Zero-Press Mini-Diplomacy."""

from __future__ import annotations

from typing import Final

NODES: Final[tuple[str, ...]] = (
    "S1",
    "S2",
    "FS1",
    "FS2",
    "M1",
    "M2",
    "FN1",
    "FN2",
    "N1",
    "N2",
)

SUPPLY_CENTERS: Final[frozenset[str]] = frozenset({"S1", "S2", "M1", "M2", "N1", "N2"})
SOUTH_HOME_SCS: Final[frozenset[str]] = frozenset({"S1", "S2"})
NORTH_HOME_SCS: Final[frozenset[str]] = frozenset({"N1", "N2"})
MIDFIELD_SCS: Final[frozenset[str]] = frozenset({"M1", "M2"})
FLANK_NODES: Final[frozenset[str]] = frozenset({"FS1", "FS2", "FN1", "FN2"})

ADJACENCY: Final[dict[str, tuple[str, ...]]] = {
    "S1": ("S2", "FS1", "M1"),
    "S2": ("S1", "FS2", "M2"),
    "FS1": ("S1", "M1", "FN1"),
    "FS2": ("S2", "M2", "FN2"),
    "M1": ("S1", "FS1", "M2", "FN1", "N1"),
    "M2": ("S2", "FS2", "M1", "FN2", "N2"),
    "FN1": ("N1", "M1", "FS1"),
    "FN2": ("N2", "M2", "FS2"),
    "N1": ("N2", "FN1", "M1"),
    "N2": ("N1", "FN2", "M2"),
}

ADJACENCY_SET: Final[dict[str, frozenset[str]]] = {
    node: frozenset(neighbors) for node, neighbors in ADJACENCY.items()
}

# Precomputed shortest-path distances between all node pairs (BFS)
def _compute_all_pairs_shortest_paths() -> dict[str, dict[str, int]]:
    dists: dict[str, dict[str, int]] = {}
    for start in NODES:
        dist: dict[str, int] = {start: 0}
        queue = [start]
        head = 0
        while head < len(queue):
            curr = queue[head]
            head += 1
            for nxt in ADJACENCY[curr]:
                if nxt not in dist:
                    dist[nxt] = dist[curr] + 1
                    queue.append(nxt)
        dists[start] = dist
    return dists


SHORTEST_PATHS: Final[dict[str, dict[str, int]]] = _compute_all_pairs_shortest_paths()

# Symmetry involutions:
# Team flip (S <-> N)
FLIP_TEAM_NODE: Final[dict[str, str]] = {
    "S1": "N1",
    "S2": "N2",
    "FS1": "FN1",
    "FS2": "FN2",
    "M1": "M1",
    "M2": "M2",
    "FN1": "FS1",
    "FN2": "FS2",
    "N1": "S1",
    "N2": "S2",
}

# Side flip (1 <-> 2)
FLIP_SIDE_NODE: Final[dict[str, str]] = {
    "S1": "S2",
    "S2": "S1",
    "FS1": "FS2",
    "FS2": "FS1",
    "M1": "M2",
    "M2": "M1",
    "FN1": "FN2",
    "FN2": "FN1",
    "N1": "N2",
    "N2": "N1",
}


def is_adjacent(src: str, dst: str) -> bool:
    """Return True if dst is directly adjacent to src."""
    return dst in ADJACENCY_SET.get(src, frozenset())


def transform_node(node: str, flip_team: bool, flip_side: bool) -> str:
    """Apply team (S<->N) and/or side (1<->2) graph automorphisms."""
    res = FLIP_TEAM_NODE[node] if flip_team else node
    res = FLIP_SIDE_NODE[res] if flip_side else res
    return res
