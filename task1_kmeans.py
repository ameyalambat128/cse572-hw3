from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np


DistanceMetric = Literal["euclidean", "cosine", "jaccard"]
StopCondition = Literal["combined", "no_change", "sse_increase", "max_iter"]


@dataclass
class KMeansResult:
    centroids: np.ndarray
    labels: np.ndarray
    sse: float
    n_iter: int
    runtime: float
    stop_reason: str


class KMeans:
    def __init__(
        self,
        n_clusters: int,
        distance: DistanceMetric = "euclidean",
        max_iter: int = 500,
        tol: float = 1e-4,
        stop_condition: StopCondition = "combined",
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.distance = distance
        self.max_iter = max_iter
        self.tol = tol
        self.stop_condition = stop_condition
        self.random_state = random_state

    def _initialize_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, self.n_clusters, replace=False)
        return X[indices].copy()

    def _assign_clusters(
        self, X: np.ndarray, centroids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.distance == "euclidean":
            return self._assign_euclidean(X, centroids)
        if self.distance == "cosine":
            return self._assign_cosine(X, centroids)
        if self.distance == "jaccard":
            return self._assign_jaccard(X, centroids)
        raise ValueError(f"Unsupported distance metric: {self.distance}")

    @staticmethod
    def _assign_euclidean(
        X: np.ndarray, centroids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Squared Euclidean distances using vectorized formula
        X_norm_sq = np.sum(X * X, axis=1, keepdims=True)  # (n_samples, 1)
        C_norm_sq = np.sum(centroids * centroids, axis=1, keepdims=True).T  # (1, k)
        cross = X @ centroids.T  # (n_samples, k)
        dists_sq = np.maximum(X_norm_sq + C_norm_sq - 2.0 * cross, 0.0)
        labels = np.argmin(dists_sq, axis=1)
        min_dists = np.sqrt(dists_sq[np.arange(X.shape[0]), labels])
        return labels, min_dists

    @staticmethod
    def _assign_cosine(
        X: np.ndarray, centroids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        eps = 1e-12
        X_norm = np.linalg.norm(X, axis=1, keepdims=True)  # (n_samples, 1)
        C_norm = np.linalg.norm(centroids, axis=1, keepdims=True).T  # (1, k)
        # Avoid division by zero
        denom = np.maximum(X_norm * C_norm, eps)
        sims = (X @ centroids.T) / denom
        sims = np.clip(sims, -1.0, 1.0)
        dists = 1.0 - sims
        labels = np.argmin(dists, axis=1)
        min_dists = dists[np.arange(X.shape[0]), labels]
        return labels, min_dists

    @staticmethod
    def _assign_jaccard(
        X: np.ndarray, centroids: np.ndarray, batch_size: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Generalized Jaccard for non-negative vectors:
        # J(x, y) = sum_d min(x_d, y_d) / sum_d max(x_d, y_d)
        # distance = 1 - J
        n_samples = X.shape[0]
        k = centroids.shape[0]
        labels = np.empty(n_samples, dtype=int)
        min_dists = np.empty(n_samples, dtype=float)
        eps = 1e-12

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            X_batch = X[start:end]  # (b, d)
            # (b, k, d)
            mins = np.minimum(X_batch[:, None, :], centroids[None, :, :])
            maxs = np.maximum(X_batch[:, None, :], centroids[None, :, :])
            inter = np.sum(mins, axis=2)
            union = np.sum(maxs, axis=2) + eps
            sims = inter / union
            dists = 1.0 - sims  # (b, k)
            batch_labels = np.argmin(dists, axis=1)
            batch_min_dists = dists[np.arange(end - start), batch_labels]
            labels[start:end] = batch_labels
            min_dists[start:end] = batch_min_dists

        return labels, min_dists

    def fit(self, X: np.ndarray) -> KMeansResult:
        rng = np.random.default_rng(self.random_state)
        centroids = self._initialize_centroids(X, rng)

        prev_sse: float | None = None
        start_time = time.time()
        stop_reason = "max_iter"

        for it in range(self.max_iter):
            labels, dists = self._assign_clusters(X, centroids)
            sse = float(np.sum(dists * dists))

            # SSE increase criterion
            if (
                prev_sse is not None
                and self.stop_condition in ("combined", "sse_increase")
                and sse > prev_sse
            ):
                stop_reason = "sse_increase"
                break

            # Update centroids
            new_centroids = np.empty_like(centroids)
            for k in range(self.n_clusters):
                members = X[labels == k]
                if members.size == 0:
                    # Reinitialize empty cluster to a random data point
                    new_centroids[k] = X[rng.integers(0, X.shape[0])]
                else:
                    new_centroids[k] = members.mean(axis=0)

            # Centroid movement criterion
            centroid_shift = float(np.linalg.norm(new_centroids - centroids))
            if self.stop_condition in ("combined", "no_change") and centroid_shift < self.tol:
                centroids = new_centroids
                stop_reason = "no_change"
                prev_sse = sse
                it += 1
                break

            centroids = new_centroids
            prev_sse = sse

        else:
            # Recompute labels and SSE at the end of max_iter loop
            labels, dists = self._assign_clusters(X, centroids)
            sse = float(np.sum(dists * dists))

        runtime = time.time() - start_time
        n_iter = it if stop_reason == "sse_increase" else it + 1

        return KMeansResult(
            centroids=centroids,
            labels=labels,
            sse=sse,
            n_iter=n_iter,
            runtime=runtime,
            stop_reason=stop_reason,
        )


def load_kmeans_data(
    data_dir: str = "kmeans_data",
) -> Tuple[np.ndarray, np.ndarray]:
    data_path = f"{data_dir}/data.csv"
    label_path = f"{data_dir}/label.csv"
    X = np.loadtxt(data_path, delimiter=",", dtype=float)
    y = np.loadtxt(label_path, dtype=int)
    return X, y


def majority_vote_cluster_labels(
    y_true: np.ndarray, cluster_assignments: np.ndarray, n_clusters: int
) -> Tuple[np.ndarray, float]:
    """Assign each cluster a label by majority vote and compute accuracy."""
    cluster_to_label: Dict[int, int] = {}
    for k in range(n_clusters):
        mask = cluster_assignments == k
        if not np.any(mask):
            cluster_to_label[k] = -1
            continue
        labels_k, counts = np.unique(y_true[mask], return_counts=True)
        majority_label = int(labels_k[np.argmax(counts)])
        cluster_to_label[k] = majority_label

    y_pred = np.array([cluster_to_label[c] for c in cluster_assignments], dtype=int)
    accuracy = float(np.mean(y_pred == y_true))
    return y_pred, accuracy


def run_task1_combined_conditions() -> None:
    X, y = load_kmeans_data()
    n_clusters = int(len(np.unique(y)))
    print("Task 1: K-means with combined stop conditions")
    print(f"Number of samples: {X.shape[0]}, features: {X.shape[1]}, clusters (K): {n_clusters}")
    print()
    print(
        f"{'Metric':<10} {'SSE':>15} {'Accuracy':>12} "
        f"{'Iterations':>10} {'Time (s)':>9} {'StopReason':>12}"
    )

    for metric in ("euclidean", "cosine", "jaccard"):
        model = KMeans(
            n_clusters=n_clusters,
            distance=metric,  # type: ignore[arg-type]
            max_iter=500,
            tol=1e-4,
            stop_condition="combined",
            random_state=42,
        )
        result = model.fit(X)
        _, acc = majority_vote_cluster_labels(y, result.labels, n_clusters)
        print(
            f"{metric:<10} {result.sse:15.2f} {acc:12.4f} "
            f"{result.n_iter:10d} {result.runtime:9.2f} {result.stop_reason:>12}"
        )


def run_task1_termination_conditions() -> None:
    X, y = load_kmeans_data()
    n_clusters = int(len(np.unique(y)))
    max_iter = 100  # as suggested in the homework for this part

    print()
    print("Task 1: SSE under different terminating conditions")
    print(
        f"{'Metric':<10} {'StopCond':<12} {'SSE':>15} "
        f"{'Iterations':>10} {'Time (s)':>9}"
    )

    for metric in ("euclidean", "cosine", "jaccard"):
        for stop_cond in ("no_change", "sse_increase", "max_iter"):
            model = KMeans(
                n_clusters=n_clusters,
                distance=metric,  # type: ignore[arg-type]
                max_iter=max_iter,
                tol=1e-4,
                stop_condition=stop_cond,  # type: ignore[arg-type]
                random_state=42,
            )
            result = model.fit(X)
            print(
                f"{metric:<10} {stop_cond:<12} {result.sse:15.2f} "
                f"{result.n_iter:10d} {result.runtime:9.2f}"
            )


if __name__ == "__main__":
    run_task1_combined_conditions()
    run_task1_termination_conditions()
