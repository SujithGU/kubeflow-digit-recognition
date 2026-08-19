import hydra
import mlflow
import torch
from mlflow import MlflowClient
from omegaconf import DictConfig

# visualiser
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, F1Score, Precision, Recall
from torchvision.datasets import MNIST

from mnist_classifier.helper_utils import get_transfoms

NUM_CLASSES = 10  # mnist classes count
accuracy = Accuracy(task="multiclass", num_classes=NUM_CLASSES, average="macro")
precision = Precision(task="multiclass", num_classes=NUM_CLASSES, average="macro")
recall = Recall(task="multiclass", num_classes=NUM_CLASSES, average="macro")
f1 = F1Score(task="multiclass", num_classes=NUM_CLASSES, average="macro")


def compute_metric(y_pred, target):
    acc = accuracy(y_pred, target)
    prec = precision(y_pred, target)
    rec = recall(y_pred, target)
    f1_score = f1(y_pred, target)

    return acc, prec.item(), rec, f1_score


def eval(model, test_dataloader, loss_func, device):
    """Function to evaluate the model on test dataset batch for every epoch"""

    model.eval()  # set the model to evaluation to prevent gradient calulation across all parameters
    model.to(device)

    accuracy.to(device)
    precision.to(device)
    recall.to(device)
    f1.to(device)

    running_val_loss = 0

    acc_list = []
    prec_list = []
    recall_list = []
    f1_list = []

    with torch.no_grad():
        for images, labels in test_dataloader:
            images, labels = images.to(device), labels.to(device)

            predictions = model(images)
            loss = loss_func(predictions, labels)

            running_val_loss += loss.item() * images.shape[0]

            _, labels_predicted = predictions.max(dim=1)

            # metrics
            acc, prec, rec, f1_s = compute_metric(
                y_pred=labels_predicted, target=labels
            )
            acc_list.append(acc)
            prec_list.append(prec)
            recall_list.append(rec)
            f1_list.append(f1_s)

    torch_acc = torch.tensor(acc_list).mean()
    torch_prec = torch.tensor(prec_list).mean()
    torch_recall = torch.tensor(recall_list).mean()
    torch_f1 = torch.tensor(f1_list).mean()

    print(torch_acc)
    return torch_acc, torch_prec, torch_recall, torch_f1


def get_ml_model_by_run(model_uri):
    """Load the exact model produced by a known run. Used by the pipeline, where
    the train step already hands eval its run_id/model_uri directly."""
    return mlflow.pytorch.load_model(model_uri)


def get_ml_model_by_search(client, experiment_name, param_epoch, param_train_sample_percent):
    """Look up the most recent run matching these hyperparameters. Local/manual
    use only: as runs accumulate, matching on epochs+training_sample_percent
    alone stops uniquely identifying one run, so this doesn't scale to the
    pipeline where the exact run_id is already known."""
    experiment = client.get_experiment_by_name(name=experiment_name)
    experiment_id = experiment.experiment_id

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"params.epochs = '{param_epoch}' and params.training_sample_percent = '{param_train_sample_percent}'",
        order_by=["start_time DESC"],
    )
    run_id = runs[0].info.run_id
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    return model, run_id


def log_run_metrics(
    metrics,
    run_id,
):
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def eval_model(cfg: DictConfig):

    training_parameters = cfg.training
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Running device: {device}\n")

    # Load test MNIST dataset from torchvision datasets
    test_dataset = MNIST(root=cfg.data_dir, download=True, train=False)

    print(f"Length of the train set is: {test_dataset.__len__()}")

    num_classes = len(test_dataset.classes)  # 0-9 for mnist dataset
    print(f"Total class labels to predict = {num_classes}\n")

    # apply transformations
    test_dataset.transform = get_transfoms()

    # create a training dataloader
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=training_parameters.batch_size,
        shuffle=False,
        num_workers=training_parameters.num_workers,
        pin_memory=training_parameters.pin_memory_enabled,
    )

    # Print dataset shape
    test_features, test_labels = next(iter(test_loader))
    print(f"Feature batch shape: {test_features.size()}")
    print(f"Labels batch shape: {test_labels.size()}\n")

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    client = MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)

    # create a Model Instance: use the exact run from the pipeline if given,
    # otherwise fall back to searching by hyperparameters for local/manual runs
    if cfg.mlflow.run_id:
        run_id = cfg.mlflow.run_id
        mnist_model = get_ml_model_by_run(cfg.mlflow.model_uri)
    else:
        mnist_model, run_id = get_ml_model_by_search(
            client=client,
            experiment_name=cfg.mlflow.experiment_name,
            param_epoch=cfg.training.epochs,
            param_train_sample_percent=cfg.training.training_sample_percent,
        )

    # Define loss

    losses = nn.CrossEntropyLoss()

    # Start the training process by calling the training loop function
    accuracy, precision, recall, f1_score = eval(
        model=mnist_model, test_dataloader=test_loader, loss_func=losses, device=device
    )

    metrics = {
        "val_acc": accuracy,
        "val_precision": precision,
        "val_recall": recall,
        "val_f1_score": f1_score,
    }

    log_run_metrics(metrics=metrics, run_id=run_id)

    print(f"\nEvaluation completed for run id: {run_id}\n")


if __name__ == "__main__":
    print("Torch Version", torch.__version__)
    torch.manual_seed(100)
    eval_model()
