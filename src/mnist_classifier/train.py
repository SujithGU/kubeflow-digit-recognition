import torch
from mnist_classifier.eval import validation_epoch

def train_epoch(model,train_loader,loss_func,optimizer,device):
    """Code to perform model training image batches for every epoch"""
    model.train()
    
    running_loss = 0
    
    for images,labels in train_loader:
        # zero out gradients from past batches
        images,labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        # pass data through the model for predictions
        output = model(images)
        
        # calculate the losses based on the prediction
        loss = loss_func(output,labels)
        # calculate the gradients
        loss.backward()
        # update the model parameters based on the new gradients
        optimizer.step()

        running_loss += loss.item() * images.shape[0]
    
    epoch_loss = running_loss / len(train_loader.dataset)
    return epoch_loss

def train_and_eval(model,train_loader,val_loader,num_epochs,device,loss_func,optimizer):
    """Train MNIST CNN model"""
    model.to(device)
    train_losses = []
    val_losses = []
    val_accs = []
    
    for i in range(num_epochs):
        train_loss = train_epoch(model=model,
                    train_loader=train_loader,
                    loss_func=loss_func,
                    optimizer=optimizer,
                    device=device)
        train_losses.append(train_loss)
        
        val_loss,val_acc = validation_epoch(model=model,
                                    test_dataloader=val_loader,
                                    loss_func=loss_func,
                                    device=device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        if i%10 == 0:
            print(f"Epoch: {i}, Training Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f} , Validation Acc: {val_acc:.2f}%")
            
    metrics = [train_losses,val_losses,val_accs]
    return model, metrics