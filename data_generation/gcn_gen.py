import math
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
        noise_std: float = 0.15,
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
        self.noise_std = noise_std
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
        self.N = int(math.sqrt(self.d))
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

        G = nx.cycle_graph(self.N)

        base_features = (
            torch.randn(self.N, generator=feature_generator) * self.noise_std
        )

        nx_seed = int(
            torch.randint(0, 100000, (1,), generator=feature_generator).item()
        )

        while True:
            G = nx.erdos_renyi_graph(self.N, p=0.67, seed=nx_seed)

            valid_targets = [n for n, d in G.degree() if 2 <= d <= self.N // 2]

            target = None
            n_signal = []
            nn_signal = []

            for t in valid_targets:
                neighbors = list(G.neighbors(t))
                non_neighbors = [n for n in G.nodes() if n not in neighbors and n != t]

                deg_n_counts = {}
                for n in neighbors:
                    d = G.degree(n)
                    deg_n_counts[d] = deg_n_counts.get(d, 0) + 1

                deg_nn_map = {}
                for nn in non_neighbors:
                    d = G.degree(nn)
                    deg_nn_map.setdefault(d, []).append(nn)

                can_match = True
                temp_nn_signal = []
                for d, count in deg_n_counts.items():
                    if d not in deg_nn_map or len(deg_nn_map[d]) < count:
                        can_match = False
                        break
                    temp_nn_signal.extend(deg_nn_map[d][:count])

                if can_match:
                    temp_unselected = [
                        n
                        for n in G.nodes()
                        if n not in [t] + neighbors + temp_nn_signal
                    ]

                    # lookahead check: ensure no unselected node mimics a hub
                    has_spurious_hub = False
                    for u in temp_unselected:
                        u_neighbors = list(G.neighbors(u))
                        if not u_neighbors:
                            continue

                        is_exclusively_n_signal = all(
                            nbr in neighbors for nbr in u_neighbors
                        )
                        is_exclusively_nn_signal = all(
                            nbr in temp_nn_signal for nbr in u_neighbors
                        )

                        if is_exclusively_n_signal or is_exclusively_nn_signal:
                            has_spurious_hub = True
                            break

                    if not has_spurious_hub:
                        target = t
                        n_signal = neighbors
                        nn_signal = temp_nn_signal
                        break

            if target is not None:
                break

            nx_seed += 1

        nx.set_edge_attributes(G, 1.0, "weight")

        # --- Topological Noise Injection ---
        if self.edge_rewire_prob > 0.0 or self.edge_dropout_prob > 0.0:
            topo_generator = torch.Generator().manual_seed(pair_seed + 999)

            # 1. Edge Rewiring
            if self.edge_rewire_prob > 0.0:
                edges = list(G.edges())
                nodes = list(G.nodes())
                for u, v in edges:
                    if (
                        torch.rand(1, generator=topo_generator).item()
                        < self.edge_rewire_prob
                    ):
                        G.remove_edge(u, v)
                        # Pick a random new edge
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

            # 2. Edge Dropout
            if self.edge_dropout_prob > 0.0:
                edges = list(G.edges())
                for u, v in edges:
                    if (
                        torch.rand(1, generator=topo_generator).item()
                        < self.edge_dropout_prob
                    ):
                        G.remove_edge(u, v)
        # -----------------------------------

        unselected = [n for n in G.nodes() if n not in [target] + n_signal + nn_signal]

        HIGH_VAL = 5.0
        LOW_VAL = -5.0
        num_sig = len(n_signal)

        noise_target = base_features[0]
        noise_high = base_features[1 : 1 + num_sig]
        noise_low = base_features[1 + num_sig : 1 + 2 * num_sig]
        noise_unselected = base_features[1 + 2 * num_sig :]

        high_vals = HIGH_VAL + noise_high
        low_vals = LOW_VAL + noise_low

        shuffled_features = torch.zeros(self.N)
        shuffled_features[target] = noise_target

        for i, n in enumerate(unselected):
            shuffled_features[n] = noise_unselected[i]

        # distribute the exact same high_vals and low_vals based on class
        if y == 1:
            for i, n in enumerate(n_signal):
                shuffled_features[n] = high_vals[i]
            for i, n in enumerate(nn_signal):
                shuffled_features[n] = low_vals[i]
        else:
            for i, n in enumerate(n_signal):
                shuffled_features[n] = low_vals[i]
            for i, n in enumerate(nn_signal):
                shuffled_features[n] = high_vals[i]

        # shift the entire identical multiset up by 5.0
        base_features = shuffled_features + 5.0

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
    noise_std: float = 0.15,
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
