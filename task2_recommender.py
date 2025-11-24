from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


def _import_surprise():
    try:
        from surprise import Dataset, Reader, SVD, KNNBasic, accuracy
        from surprise.model_selection import KFold
    except ImportError as exc:  # pragma: no cover - import error path
        raise SystemExit(
            "The 'surprise' library is required for Task 2.\n"
            "Install it with:\n"
            "  pip install scikit-surprise\n"
        ) from exc
    return Dataset, Reader, SVD, KNNBasic, accuracy, KFold


@dataclass
class CVStats:
    rmse_mean: float
    mae_mean: float
    rmse_values: List[float]
    mae_values: List[float]


def load_ratings_dataset(ratings_path: str = "ratings_small.csv"):
    """
    Load the movie ratings dataset for Surprise.

    Expected CSV format (with header):
        userId,movieId,rating,timestamp
    """
    Dataset, Reader, _, _, _, _ = _import_surprise()
    reader = Reader(
        line_format="user item rating timestamp",
        sep=",",
        skip_lines=1,
        rating_scale=(0.5, 5.0),
    )
    data = Dataset.load_from_file(ratings_path, reader=reader)
    return data


def cross_validate_algorithm(
    data,
    algo_factory: Callable[[], object],
    n_splits: int = 5,
    random_state: int = 42,
) -> CVStats:
    Dataset, Reader, SVD, KNNBasic, accuracy, KFold = _import_surprise()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rmse_values: List[float] = []
    mae_values: List[float] = []

    for trainset, testset in kf.split(data):
        algo = algo_factory()
        algo.fit(trainset)
        predictions = algo.test(testset)
        rmse = accuracy.rmse(predictions, verbose=False)
        mae = accuracy.mae(predictions, verbose=False)
        rmse_values.append(rmse)
        mae_values.append(mae)

    rmse_mean = sum(rmse_values) / len(rmse_values)
    mae_mean = sum(mae_values) / len(mae_values)
    return CVStats(
        rmse_mean=rmse_mean,
        mae_mean=mae_mean,
        rmse_values=rmse_values,
        mae_values=mae_values,
    )


def run_task2_part_c_d(ratings_path: str = "ratings_small.csv") -> Dict[str, CVStats]:
    """
    Part (c) and (d):
    - Compute average MAE and RMSE of PMF, user-based CF, item-based CF.
    - Compare their mean performances.
    """
    Dataset, Reader, SVD, KNNBasic, accuracy, KFold = _import_surprise()
    data = load_ratings_dataset(ratings_path)

    def pmf_factory():
        # SVD with biased=False is equivalent to PMF
        return SVD(biased=False, random_state=42)

    def user_cf_factory():
        return KNNBasic(
            sim_options={"name": "cosine", "user_based": True},
            verbose=False,
        )

    def item_cf_factory():
        return KNNBasic(
            sim_options={"name": "cosine", "user_based": False},
            verbose=False,
        )

    algos: Dict[str, Callable[[], object]] = {
        "PMF": pmf_factory,
        "UserCF": user_cf_factory,
        "ItemCF": item_cf_factory,
    }

    results: Dict[str, CVStats] = {}
    print("Task 2 (c)(d): PMF vs UserCF vs ItemCF (5-fold CV, similarity=cosine)")
    print(f"{'Algo':<10} {'RMSE_mean':>10} {'MAE_mean':>10}")

    for name, factory in algos.items():
        stats = cross_validate_algorithm(data, factory)
        results[name] = stats
        print(f"{name:<10} {stats.rmse_mean:10.4f} {stats.mae_mean:10.4f}")

    return results


def run_task2_part_e(ratings_path: str = "ratings_small.csv") -> Dict[str, Dict[str, CVStats]]:
    """
    Part (e):
    Examine impact of cosine, MSD, Pearson similarities on
    User-based and Item-based Collaborative Filtering.
    """
    Dataset, Reader, SVD, KNNBasic, accuracy, KFold = _import_surprise()
    data = load_ratings_dataset(ratings_path)

    similarities = ["cosine", "msd", "pearson"]
    results: Dict[str, Dict[str, CVStats]] = {"UserCF": {}, "ItemCF": {}}

    print()
    print("Task 2 (e): Effect of similarity metrics on UserCF and ItemCF")

    for algo_name, user_based in (("UserCF", True), ("ItemCF", False)):
        print(f"\n{algo_name} (user_based={user_based}):")
        print(f"{'Sim':<10} {'RMSE_mean':>10} {'MAE_mean':>10}")
        for sim in similarities:
            def factory(sim_name=sim, user_based_flag=user_based):
                return KNNBasic(
                    sim_options={"name": sim_name, "user_based": user_based_flag},
                    verbose=False,
                )

            stats = cross_validate_algorithm(data, factory)
            results[algo_name][sim] = stats
            print(f"{sim:<10} {stats.rmse_mean:10.4f} {stats.mae_mean:10.4f}")

    # Optional plotting (user can comment out if not needed)
    try:  # pragma: no cover - plotting path
        import matplotlib.pyplot as plt

        for algo_name in ("UserCF", "ItemCF"):
            rmses = [results[algo_name][s].rmse_mean for s in similarities]
            maes = [results[algo_name][s].mae_mean for s in similarities]

            x = range(len(similarities))
            plt.figure()
            plt.plot(x, rmses, marker="o", label="RMSE")
            plt.plot(x, maes, marker="s", label="MAE")
            plt.xticks(x, similarities)
            plt.xlabel("Similarity metric")
            plt.ylabel("Error")
            plt.title(f"{algo_name}: impact of similarity metric")
            plt.legend()
            plt.tight_layout()
            # Do not save automatically to avoid creating tracked files.
            # User can call plt.savefig(...) if they want images for the report.
        # Show all plots at once
        # plt.show()
    except Exception:
        pass

    return results


def run_task2_part_f_g(
    ratings_path: str = "ratings_small.csv",
    k_values: List[int] | None = None,
) -> Tuple[Dict[int, CVStats], Dict[int, CVStats]]:
    """
    Part (f)(g):
    Examine how the number of neighbors affects UserCF and ItemCF.
    """
    Dataset, Reader, SVD, KNNBasic, accuracy, KFold = _import_surprise()
    data = load_ratings_dataset(ratings_path)

    if k_values is None:
        k_values = [5, 10, 20, 40, 80]

    user_results: Dict[int, CVStats] = {}
    item_results: Dict[int, CVStats] = {}

    print()
    print("Task 2 (f)(g): Effect of number of neighbors K (similarity=cosine)")

    print("\nUser-based CF:")
    print(f"{'K':>5} {'RMSE_mean':>10} {'MAE_mean':>10}")
    for k in k_values:
        def user_factory(k_neighbors=k):
            return KNNBasic(
                k=k_neighbors,
                sim_options={"name": "cosine", "user_based": True},
                verbose=False,
            )

        stats = cross_validate_algorithm(data, user_factory)
        user_results[k] = stats
        print(f"{k:5d} {stats.rmse_mean:10.4f} {stats.mae_mean:10.4f}")

    print("\nItem-based CF:")
    print(f"{'K':>5} {'RMSE_mean':>10} {'MAE_mean':>10}")
    for k in k_values:
        def item_factory(k_neighbors=k):
            return KNNBasic(
                k=k_neighbors,
                sim_options={"name": "cosine", "user_based": False},
                verbose=False,
            )

        stats = cross_validate_algorithm(data, item_factory)
        item_results[k] = stats
        print(f"{k:5d} {stats.rmse_mean:10.4f} {stats.mae_mean:10.4f}")

    # Identify best K (smallest RMSE) for each method
    best_user_k = min(user_results, key=lambda k: user_results[k].rmse_mean)
    best_item_k = min(item_results, key=lambda k: item_results[k].rmse_mean)
    print()
    print(f"Best K for UserCF (by RMSE): {best_user_k} (RMSE={user_results[best_user_k].rmse_mean:.4f})")
    print(f"Best K for ItemCF (by RMSE): {best_item_k} (RMSE={item_results[best_item_k].rmse_mean:.4f})")

    # Optional plotting (user can comment out if not needed)
    try:  # pragma: no cover - plotting path
        import matplotlib.pyplot as plt

        user_rmses = [user_results[k].rmse_mean for k in k_values]
        item_rmses = [item_results[k].rmse_mean for k in k_values]

        plt.figure()
        plt.plot(k_values, user_rmses, marker="o", label="UserCF RMSE")
        plt.plot(k_values, item_rmses, marker="s", label="ItemCF RMSE")
        plt.xlabel("Number of neighbors (K)")
        plt.ylabel("RMSE")
        plt.title("Effect of K on UserCF and ItemCF")
        plt.legend()
        plt.tight_layout()
        # User can call plt.savefig(...) or plt.show() when generating the report.
    except Exception:
        pass

    return user_results, item_results


if __name__ == "__main__":
    # By default, run all Task 2 experiments assuming ratings_small.csv is in CWD.
    run_task2_part_c_d()
    run_task2_part_e()
    run_task2_part_f_g()

