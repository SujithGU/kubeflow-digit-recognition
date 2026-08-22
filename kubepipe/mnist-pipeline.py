from kfp import compiler, dsl


@dsl.container_component
def train_op(
    epochs: int,
    training_sample_percent: float,
    mlflow_run_id: dsl.OutputPath(str),
    mlflow_model_uri: dsl.OutputPath(str),
):
    return dsl.ContainerSpec(
        image="sujigu/mnist-digit-classifier:latest",
        command=["python", "-m", "mnist_classifier.train"],
        args=[
            "--config-path=/app/conf",
            "mlflow.tracking_uri=http://host.minikube.internal:5000",
            f"training.epochs={epochs}",
            f"kubeflow_output.run_id_path={mlflow_run_id}",
            f"kubeflow_output.model_uri_path={mlflow_model_uri}",
            f"training.training_sample_percent={training_sample_percent}",
        ],
    )


@dsl.container_component
def evaluate_op(mlflow_run_id: str, mlflow_model_uri: str):
    return dsl.ContainerSpec(
        image="sujigu/mnist-digit-classifier:latest",
        command=["python", "-m", "mnist_classifier.eval"],
        args=[
            "--config-path=/app/conf",
            "mlflow.tracking_uri=http://host.minikube.internal:5000",
            f"mlflow.run_id={mlflow_run_id}",
            f"mlflow.model_uri={mlflow_model_uri}",
        ],
    )


@dsl.container_component
def promote_op():
    return dsl.ContainerSpec(
        image="sujigu/mnist-digit-classifier:latest",
        command=["python", "-m", "mnist_classifier.promote"],
        args=[
            "--config-path=/app/conf",
            "mlflow.tracking_uri=http://host.minikube.internal:5000",
        ],
    )


@dsl.pipeline(name="mnist-train-eval")
def mnist_pipeline(
    run_name: str, epochs: int = 1, training_sample_percent: float = 0.5
):
    train_v1 = train_op(
        epochs=epochs,
        training_sample_percent=training_sample_percent,
    )
    eval_1 = evaluate_op(
        mlflow_run_id=train_v1.outputs["mlflow_run_id"],
        mlflow_model_uri=train_v1.outputs["mlflow_model_uri"],
    )

    promote_op().after(eval_1)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=mnist_pipeline, package_path="kubepipe/mnist_pipeline.yaml"
    )
