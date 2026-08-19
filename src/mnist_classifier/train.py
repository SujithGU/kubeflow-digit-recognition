from pathlib import Path

import hydra
import mlflow

# visualiser
import torch
from omegaconf import DictConfig
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchmetrics import Accuracy
from torchvision.datasets import MNIST

from mnist_classifier.helper_utils import get_transfoms, random_split_dataset
from mnist_classifier.model import MNISTModel

accuracy = None


def train_epoch(model, train_loader, loss_func, optimizer, device):
    """Code to perform model training image batches for every epoch"""
    model.train()

    running_loss = 0
    acc_list = []

    for images, labels in train_loader:
        # zero out gradients from past batches
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # pass data through the model for predictions
        output = model(images)

        # calculate the losses based on the prediction
        loss = loss_func(output, labels)
        _, labels_predicted = output.max(dim=1)
        # calculate the gradients
        loss.backward()
        # update the model parameters based on the new gradients
        optimizer.step()

        running_acc = accuracy(labels_predicted, labels).item()
        acc_list.append(running_acc)

        running_loss += loss.item() * images.shape[0]

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = torch.tensor(acc_list).mean()

    return epoch_loss, epoch_acc


def train(model, train_loader, num_epochs, device, loss_func, optimizer, num_classes):
    """Train MNIST CNN model"""
    global accuracy

    model.to(device)
    train_losses = []
    training_accs = []

    # training metric
    accuracy = Accuracy(task="multiclass", num_classes=num_classes, average="macro")
    accuracy.to(device=device)

    for i in range(num_epochs):
        train_loss, training_acc = train_epoch(
            model=model,
            train_loader=train_loader,
            loss_func=loss_func,
            optimizer=optimizer,
            device=device,
        )

        train_losses.append(train_loss)
        training_accs.append(training_acc)

        if i % 10 == 0:
            print(
                f"Epoch: {i}, Training Loss: {train_loss:.4f} | Training Acc: {training_acc * 100:.2f}%"
            )

    metrics = [train_losses, training_accs]
    return model, metrics


def create_train_holdout_set(train_dataset: Dataset, train_fraction=1.0):
    """Create training and holdout sets for experimentation"""
    train_holdout, train_actual = random_split_dataset(
        train_dataset, split_fract=[1 - train_fraction, train_fraction]
    )
    print(f"Length of the complete dataset : {train_dataset.__len__()}")
    print(f"Length of the holdout set: {len(train_holdout)} ")
    print(f"Length of the training set: {len(train_actual)} ")
    print(len(train_actual))
    return train_holdout, train_actual


def log_run_metric(
    trained_model,
    tracking_uri,
    model_name,
    experiment_name,
    training_params,
    training_metrics,
):

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name=experiment_name)

    metrics = {
        "train_acc": round(torch.tensor(training_metrics).mean().item(), 4),
    }

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(training_params)

        mlflow.log_metrics(metrics)

        info = mlflow.pytorch.log_model(
            trained_model,
            artifact_path="model",
            registered_model_name=experiment_name,
        )
        run_id = run.info.run_id
        model_uri = f"models:/{experiment_name}/{info.registered_model_version}"

        return run_id, model_uri


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def train_model(cfg: DictConfig):
    training_parameters = cfg.training
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Running device: {device}\n")

    # Load MNIST dataset from torchvision datasets
    train_dataset_complete = MNIST(root=cfg.data_dir, download=True, train=True)

    # create a random split from training set if required for experimentation
    _, train_dataset = create_train_holdout_set(
        train_dataset=train_dataset_complete,
        train_fraction=training_parameters.training_sample_percent,
    )

    print(f"Length of the train set is: {train_dataset.__len__()}")

    num_classes = len(train_dataset.dataset.classes)  # 0-9 for mnist dataset
    print(f"Total class labels to predict = {num_classes}\n")

    # apply transformations
    train_dataset.dataset.transform = get_transfoms()

    # create a training dataloader
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=training_parameters.batch_size,
        shuffle=True,
        num_workers=training_parameters.num_workers,
        pin_memory=training_parameters.pin_memory_enabled,
    )

    # Print dataset shape
    train_features, train_labels = next(iter(train_loader))
    print(f"Feature batch shape: {train_features.size()}")
    print(f"Labels batch shape: {train_labels.size()}\n")

    # create a Model Instance
    mnist_model = MNISTModel(num_classes=num_classes)

    # Define loss and optimisers

    losses = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        mnist_model.parameters(),
        lr=training_parameters.lr,
        weight_decay=training_parameters.weight_decay,
    )

    # Start the training process by calling the training loop function
    trained_model, training_metrics = train(
        model=mnist_model,
        train_loader=train_loader,
        loss_func=losses,
        optimizer=optimizer,
        num_epochs=training_parameters.epochs,
        device=device,
        num_classes=num_classes,
    )

    run_id, model_uri = log_run_metric(
        trained_model=trained_model,
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri,
        model_name=cfg.mlflow.model_name,
        training_params=training_parameters,
        training_metrics=training_metrics[1],
    )

    # for Kubeflow pipeline
    if cfg.kubeflow_output.run_id_path:
        Path(cfg.kubeflow_output.run_id_path).write_text(run_id)
    if cfg.kubeflow_output.model_uri_path:
        Path(cfg.kubeflow_output.model_uri_path).write_text(model_uri)

    print(f"\nModel Trained and Stored under run id: {run_id}\n")


if __name__ == "__main__":
    print("Torch Version", torch.__version__)
    torch.manual_seed(100)
    train_model()
