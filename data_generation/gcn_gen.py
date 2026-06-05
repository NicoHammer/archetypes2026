from pathlib import Path

import networkx as nx
import torch
from torch.utils.data import Dataset

from config import config
from data_generation.label import Label


class GCNDataset(Dataset):
    """Procedural dataset for a baseline GCN classification task."""

    def __init__(
        self,
        size: int | None = None,
        n: int | None = None,
        noise_std: float | None = None,
        edge_dropout_prob: float | None = None,
        edge_rewire_prob: float | None = None,
        seed: int = 42,
    ) -> None:
        self.size = (
            size
            if size is not None
            else (config.data.num_samples + config.data.test_size)
        )
        self.d = n if n is not None else config.data.input_dim
        self.noise_std = noise_std if noise_std is not None else config.gcn.noise_std
        self.edge_dropout_prob = (
            edge_dropout_prob
            if edge_dropout_prob is not None
            else config.gcn.edge_dropout_prob
        )
        self.edge_rewire_prob = (
            edge_rewire_prob
            if edge_rewire_prob is not None
            else config.gcn.edge_rewire_prob
        )
        self.seed = seed

        # calculate graph size N based on vector dimension d
        self.N = int(self.d**0.5)
        if self.N * self.N != self.d:
            raise ValueError(f"Vector dimension d={self.d} must be a perfect square.")
        if self.N < 8 or self.N % 4 != 0:
            raise ValueError("N must be a multiple of 4 (>= 8) for these archetypes.")

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, Label]:
        pair_seed = self.seed + (idx // 2)
        feature_generator = torch.Generator().manual_seed(pair_seed)
        shuffle_generator = torch.Generator().manual_seed(self.seed + idx)

        y = idx % 2

        G = nx.DiGraph()
        G.add_nodes_from(range(self.N))

        for i in range(self.N):
            for j in range(self.N):
                if i != j:
                    G.add_edge(i, j, weight=0.0)

        # node roles:
        # 0, 1: the twins
        # 2, 3: the handlers (firewalls)
        # 7: the anchor
        # 4, 5, 6: the random routing fabric

        core_edges = [
            (0, 2),
            (1, 3),  # twins point to handlers
            (2, 1),
            (3, 0),  # handlers point back to opposite twins (CNN Cover-Up)
        ]

        # generate the random routing fabric
        fabric_nodes = [4, 5, 6]
        fabric_edges = []
        for u in fabric_nodes:
            for v in fabric_nodes:
                if u != v and torch.rand(1, generator=feature_generator).item() < 0.4:
                    fabric_edges.append((u, v))

        # randomly assign roles within the fabric
        shuffled_fabric = torch.randperm(3, generator=feature_generator).tolist()
        true_gate = fabric_nodes[shuffled_fabric[0]]
        false_gate = fabric_nodes[shuffled_fabric[1]]

        # sever all incoming fabric edges to the true gate
        # guarantees the negative signal (routed to false gate) cannot reach the true gate and anchor
        fabric_edges = [(u, v) for (u, v) in fabric_edges if v != true_gate]
        core_edges.extend(fabric_edges)

        # ensure the true gate reaches the anchor
        core_edges.append((2, true_gate))
        core_edges.append((true_gate, 7))

        # ensure the false gate receives signal but doesn't directly reach the anchor
        core_edges.append((3, false_gate))

        # symmetrical grafting
        # remove the anchor [7] from the grafting pool
        for u in fabric_nodes:
            # random incoming to twins
            if torch.rand(1, generator=feature_generator).item() < 0.3:
                core_edges.append((u, 0))
                core_edges.append((u, 1))

        for u, v in core_edges:
            G[u][v]["weight"] = 1.0

        base_features = (
            torch.randn(self.N, generator=feature_generator) * self.noise_std
        )

        # feature assignment
        base_features[7] += 100.0

        shuffled_features = base_features.clone()

        f_pos = 30.0
        f_neg = -30.0

        if y == 1:
            # Class 1: +30 routes to Handler A (2) -> True Gate -> Anchor (7)
            shuffled_features[0] += f_pos
            shuffled_features[1] += f_neg
        else:
            # Class 0: -30 routes to Handler A (2) -> True Gate -> Anchor (7)
            shuffled_features[0] += f_neg
            shuffled_features[1] += f_pos

        base_features = shuffled_features

        # topological noise injection
        if self.edge_rewire_prob > 0.0 or self.edge_dropout_prob > 0.0:
            topo_generator = torch.Generator().manual_seed(pair_seed + 999)

            # edge rewiring
            if self.edge_rewire_prob > 0.0:
                edges = list(G.edges())
                nodes = list(G.nodes())
                for u, v in edges:
                    if (
                        torch.rand(1, generator=topo_generator).item()
                        < self.edge_rewire_prob
                    ):
                        G.remove_edge(u, v)
                        # pick a random new edge
                        while True:
                            new_u = nodes[
                                torch.randint(
                                    0, len(nodes), (1,), generator=topo_generator
                                ).item()
                            ]
                            new_v = nodes[
                                torch.randint(
                                    0, len(nodes), (1,), generator=topo_generator
                                ).item()
                            ]
                            if new_u != new_v and not G.has_edge(new_u, new_v):
                                G.add_edge(new_u, new_v, weight=1.0)
                                break

            # edge dropout
            if self.edge_dropout_prob > 0.0:
                edges = list(G.edges())
                for u, v in edges:
                    if (
                        torch.rand(1, generator=topo_generator).item()
                        < self.edge_dropout_prob
                    ):
                        G.remove_edge(u, v)

        mapping = dict(
            zip(
                G.nodes(),
                torch.randperm(self.N, generator=shuffle_generator).tolist(),
            )
        )
        G = nx.relabel_nodes(G, mapping)

        matrix = torch.zeros((self.N, self.N))

        for u, v, data in G.edges(data=True):
            matrix[u, v] = data["weight"]
            if not G.is_directed():
                matrix[v, u] = data["weight"]

        shuffled_features = torch.zeros(self.N)
        for old_idx, new_idx in mapping.items():
            shuffled_features[new_idx] = base_features[old_idx]

        matrix += torch.diag(shuffled_features)

        return matrix.flatten(), y, Label.RELATIONAL


def generate_gcn_dataset(
    save_path: str | Path,
    num_samples: int | None = None,
    n: int | None = None,
    noise_std: float | None = None,
    edge_dropout_prob: float | None = None,
    edge_rewire_prob: float | None = None,
    seed: int = 42,
    size: int = config.data.num_samples,
) -> list[tuple[torch.Tensor, int, Label]]:
    """Generate and persist a procedural GCN dataset."""
    dataset = GCNDataset(
        size=num_samples,
        n=n,
        noise_std=noise_std,
        edge_dropout_prob=edge_dropout_prob
        if edge_dropout_prob is not None
        else config.gcn.edge_dropout_prob,
        edge_rewire_prob=edge_rewire_prob
        if edge_rewire_prob is not None
        else config.gcn.edge_rewire_prob,
        seed=seed,
    )
    samples = [dataset[i] for i in range(dataset.size)]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
    return samples


if __name__ == "__main__":
    generate_gcn_dataset(
        save_path=Path("data") / "relational_raw.pt",
    )
