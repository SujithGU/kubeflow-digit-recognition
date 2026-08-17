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
    
    