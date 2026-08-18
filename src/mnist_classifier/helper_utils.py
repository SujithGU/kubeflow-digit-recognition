from typing import List

from torchvision.datasets import MNIST
from torch.utils.data import DataLoader,Dataset
from torchmetrics import Accuracy, Precision, Recall

# visualiser
import matplotlib.pyplot as plt

import random

# visualise random images with their labels
def visualise_dataset_pil(dataset:Dataset,samples=6,title=""):
    
    random_numbers = random.sample(k=samples,population=range(0,dataset.__len__()))

    dataset_samples = []
    for i in random_numbers:
        dataset_samples.append(dataset[i])

    fig, axes = plt.subplots(nrows = 2, ncols = samples // 2,figsize=(12,6))
    plt.suptitle('Data visualisation with labels for Random Samples')

    for i, ax in enumerate(axes.flat):
            image_pil, label = dataset_samples[i]

            # Displays the image on the current subplot.
            ax.imshow(image_pil, cmap='gray')
            
            # Sets the title of the subplot, with color indicating if the prediction is correct.
            title_color = 'green'
            ax.set_title(f"True: {label}", color=title_color)
            
            # Hides the axes for a cleaner visual.
            ax.axis('off')


    # Adjusts the vertical spacing between subplots.
    plt.subplots_adjust(hspace=0.3)

    # Displays the plot.
    plt.show()

def plot_training_metrics(loss_list:List[List])->None:
    assert len(loss_list) == 3
    
    train_loss , val_loss, acc_values = loss_list[0],loss_list[1], loss_list[2]

    fig, axes = plt.subplots(nrows=1,ncols=3,figsize=(15,4))

    fig.suptitle('Training Loss curves')
    axes[0].plot(range(50),train_loss,marker='o',color = 'orange')
    axes[0].set_title('Training Loss')

    axes[1].plot(range(50),val_loss,marker='o',color = 'blue')
    axes[1].set_title('Validation Loss')

    axes[2].plot(range(50),acc_values,marker='o',color = 'red')
    axes[2].set_title('accuracy')

    plt.show()
     