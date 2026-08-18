import random

# visualiser
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, random_split
from torchvision.transforms import transforms


# visualise random images with their labels
def visualise_dataset_pil(dataset: Dataset, samples=6, title=""):

    random_numbers = random.sample(k=samples, population=range(dataset.__len__()))

    dataset_samples = []
    for i in random_numbers:
        dataset_samples.append(dataset[i])

    _, axes = plt.subplots(nrows=2, ncols=samples // 2, figsize=(12, 6))
    plt.suptitle("Data visualisation with labels for Random Samples")

    for i, ax in enumerate(axes.flat):
        image_pil, label = dataset_samples[i]

        # Displays the image on the current subplot.
        ax.imshow(image_pil, cmap="gray")

        # Sets the title of the subplot, with color indicating if the prediction is correct.
        title_color = "green"
        ax.set_title(f"True: {label}", color=title_color)

        # Hides the axes for a cleaner visual.
        ax.axis("off")

    # Adjusts the vertical spacing between subplots.
    plt.subplots_adjust(hspace=0.3)

    # Displays the plot.
    plt.show()


def plot_training_metrics(loss_list: list[list]) -> None:

    train_loss, acc_values = loss_list[0], loss_list[1]

    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(15, 4))

    fig.suptitle("Training Loss curves")
    axes[0].plot(range(len(train_loss)), train_loss, marker="o", color="orange")
    axes[0].set_title("Training Loss")

    axes[1].plot(range(len(acc_values)), acc_values, marker="o", color="red")
    axes[1].set_title("Training accuracy")

    plt.show()


def plot_evaluation_metrics(metrics: list) -> None:
    """Bar chart of the final evaluation metrics (accuracy, precision, recall, f1)."""

    metrics_title = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [float(m) for m in metrics]

    _, ax = plt.subplots(figsize=(12, 8))
    bars = ax.bar(metrics_title, values, color="#256abf", width=0.6, zorder=3)

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Performance")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    plt.show()


def random_split_dataset(dataset: Dataset, split_fract: list[float], seed=42):
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset=dataset, lengths=split_fract, generator=generator)


def get_transfoms():
    # Torch transformation to dataset
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=0.1307, std=0.3081)]
    )

    return transform
