import torch

def validation_epoch(model,test_dataloader,loss_func,device):
    """Function to evaluate the model on test dataset batch for every epoch"""
    
    model.eval() # set the model to evaluation to prevent gradient calulation across all parameters
    running_val_loss = 0
    total_labels = 0
    correct = 0
    
    with torch.no_grad():
        for images, labels in test_dataloader:
            images,labels = images.to(device), labels.to(device)
            
            predictions = model(images)
            loss = loss_func(predictions,labels)
            
            running_val_loss += loss.item() * images.shape[0]
            
            _,labels_predicted = predictions.max(dim=1)
            total_labels += labels.shape[0]
            
            correct += (labels_predicted==labels).sum().item()
            
    epoch_val_loss = running_val_loss / len(test_dataloader.dataset)
    epoch_acc = (correct / total_labels) * 100.0
    
    return epoch_val_loss,epoch_acc