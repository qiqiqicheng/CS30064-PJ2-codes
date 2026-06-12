import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A
from models.vgg import VGG_A_BatchNorm # you need to implement this network
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = 2 if torch.cuda.device_count() > 0 else 0 
num_workers = 4
batch_size = 128
max_epochs = 30

# Path setup
module_path = os.path.dirname(os.getcwd())
script_dir = os.path.dirname(os.path.abspath(__file__))
home_path = module_path
output_dir = os.path.join(script_dir, 'outputs', 'loss_landscape')
os.makedirs(output_dir, exist_ok=True)

# Device Configuration
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(device_id)}")



# Initialize your data loader and
# make sure that dataloader works
# as expected by observing one
# sample from it.
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X,y in train_loader:
    print(X[0])
    print(y[0])
    print(X[0].shape)
    img = np.transpose(X[0], [1,2,0])
    plt.imshow(img*0.5 + 0.5)
    plt.savefig('sample.png')
    print(X[0].max())
    print(X[0].min())
    break


# Set a random seed to ensure reproducible results
def set_random_seeds(seed_value=42):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_random_seeds(42)

def get_accuracy(model, data_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in data_loader:
            x, y = data
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total


# We use this function to complete the entire
# training process. In order to plot the loss landscape,
# you need to record the loss value of each step.
# Of course, as before, you can test your model
# after drawing a training round and save the curve
# to observe the training
def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None):
    model.to(device)
    loss_curve = []
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0
    
    for epoch in range(epochs_n):
        model.train()
        for data in tqdm(train_loader, desc=f"Training: {epoch+1}/{epochs_n}", unit='batch'):
            x, y = data
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()
            optimizer.step()
            
            loss_curve.append(loss.item())
        
        val_accuracy = get_accuracy(model, val_loader)
        print(f"Epoch {epoch+1}/{epochs_n}, Validation Accuracy: {val_accuracy:.4f}")
        
        if val_accuracy > max_val_accuracy:
            max_val_accuracy = val_accuracy
            max_val_accuracy_epoch = epoch + 1
            if best_model_path:
                torch.save(model.state_dict(), best_model_path)
        
        if scheduler is not None:
            scheduler.step()
        
    print(f"Best Validation Accuracy: {max_val_accuracy:.4f} at epoch {max_val_accuracy_epoch}")
    return loss_curve

# Use this function to plot the final loss landscape,
# fill the area between the two curves can use plt.fill_between()
def plot_loss_landscape(vgg_a_loss_curves, vgg_bn_loss_curves, sample_step=10):
    loss_1_np = np.array(vgg_a_loss_curves, dtype=np.float32)  # [R, T]
    loss_2_np = np.array(vgg_bn_loss_curves, dtype=np.float32)  # [R, T]
    steps = np.arange(1, len(loss_1_np[0]) + 1)[::sample_step]
    loss_1_min = np.min(loss_1_np, axis=0)[::sample_step]
    loss_1_max = np.max(loss_1_np, axis=0)[::sample_step]
    loss_2_min = np.min(loss_2_np, axis=0)[::sample_step]
    loss_2_max = np.max(loss_2_np, axis=0)[::sample_step]

    plt.style.use('ggplot')
    plt.figure(figsize=(7, 5), dpi=500)
    plt.plot(steps, loss_1_min, 'g-', alpha=0.8, label='Standard VGG', linewidth=1.5)
    plt.plot(steps, loss_1_max, 'g-', alpha=0.8, linewidth=1.5)
    plt.fill_between(steps, loss_1_min, loss_1_max, color='g', alpha=0.4)
    plt.plot(steps, loss_2_min, 'r-', alpha=0.8, label='VGG with BatchNorm', linewidth=1.5)
    plt.plot(steps, loss_2_max, 'r-', alpha=0.8, linewidth=1.5)
    plt.fill_between(steps, loss_2_min, loss_2_max, color='r', alpha=0.4)
    plt.title('Loss Landscape Comparison')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'Loss_Landscape_Comparison.pdf'))
    plt.close()
    print(f"### Loss landscape visualization saved at {output_dir}")


if __name__ == "__main__":
    learning_rates = [2e-3, 1e-3, 5e-4, 1e-4]
    sample_step = 30
    
    print("### Round 1: VGG_A")
    vgg_a_loss_curves = []
    for lr in learning_rates:
        print(f"Training with learning rate: {lr}")
        model = VGG_A()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        loss_curve = train(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs_n=max_epochs,
            best_model_path=os.path.join(output_dir, f'vgg_a_lr_{lr}.pth')
        )
        vgg_a_loss_curves.append(loss_curve)
        
    print("### Round 2: VGG_A_BatchNorm")
    vgg_bn_loss_curves = []
    for lr in learning_rates:
        print(f"Training with learning rate: {lr}")
        model = VGG_A_BatchNorm()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        loss_curve = train(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs_n=max_epochs,
            best_model_path=os.path.join(output_dir, f'vgg_bn_lr_{lr}.pth')
        )
        vgg_bn_loss_curves.append(loss_curve)
        
    plot_loss_landscape(vgg_a_loss_curves, vgg_bn_loss_curves, sample_step)
