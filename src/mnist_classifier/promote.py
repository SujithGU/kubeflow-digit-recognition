"""
Script used to promote champion and challenger models based on the new evaluated model
"""

import hydra
from mlflow import MlflowClient
from omegaconf import DictConfig


def rank_versions(client: MlflowClient, name: str, metric_name: str):
    """All registered versions that have the metric, best first."""
    scored = []
    for mv in client.search_model_versions(f"name='{name}'"):
        try:
            score = client.get_run(mv.run_id).data.metrics[metric_name]
        except Exception as e:
            print(
                f"Model name or metric not found for promotion: {e}"
            )  # never evaluated, or run deleted — not a candidate
        scored.append((int(mv.version), score))
    return sorted(scored, key=lambda x: x[1], reverse=True)


def reconcile_aliases(client: MlflowClient, name: str, metric_name: str):
    ranked = rank_versions(client, name, metric_name)
    if not ranked:
        print(f"No versions of '{name}' have metric '{metric_name}'. Nothing to do.")
        return None, None

    champion_v, champion_s = ranked[0]
    client.set_registered_model_alias(name, "champion", str(champion_v))
    print(f"champion  -> v{champion_v} ({metric_name}={champion_s:.4f})")

    if len(ranked) > 1:
        challenger_v, challenger_s = ranked[1]
        client.set_registered_model_alias(name, "challenger", str(challenger_v))
        print(f"challenger-> v{challenger_v} ({metric_name}={challenger_s:.4f})")
    else:
        try:
            client.delete_registered_model_alias(name, "challenger")
        except Exception as e:
            print(
                f"No challenger model exists. Current model is the the @champion model! : {e}"
            )

    return (champion_v, champion_s), (challenger_v, challenger_s)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    registered_model_name = cfg.mlflow.experiment_name
    mlflow_tracking_uri = cfg.mlflow.tracking_uri
    tracking_metric = cfg.promote.tracking_metric

    client = MlflowClient(tracking_uri=mlflow_tracking_uri)

    print(f"Promoting for model {registered_model_name}")

    champion, challenger = reconcile_aliases(
        client=client, name=registered_model_name, metric_name=tracking_metric
    )

    print(
        f"\n Current Champion version: {champion[0]}, Metric: {tracking_metric} with score: {champion[1]}"
    )
    print(
        f"\n Current Challenger version: {challenger[0]}, Metric: {tracking_metric} with score: {challenger[1]}"
    )


if __name__ == "__main__":
    main()
