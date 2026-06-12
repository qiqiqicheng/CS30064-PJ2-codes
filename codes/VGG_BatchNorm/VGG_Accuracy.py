import os
import random
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
from tqdm import tqdm

from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ## Constants (parameters) initialization
device_id = 2 if torch.cuda.device_count() > 0 else 0 
num_workers = 4
batch_size = 128
learning_rate = 1e-3
max_epochs = 30

# Path setup
module_path = os.path.dirname(os.getcwd())
script_dir = os.path.dirname(os.path.abspath(__file__))
home_path = module_path
output_dir = os.path.join(script_dir, 'outputs', 'accuracy')
os.makedirs(output_dir, exist_ok=True)

# Device Configuration
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(device_id)}")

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

# Load data
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)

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

def train(model, optimizer, criterion, train_loader, val_loader, scheduler=None, epochs_n=100, best_model_path=None, val_steps=200):
    model.to(device)
    loss_curve = []
    train_accuracy_curve = []
    val_accuracy_curve = []
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0

    global_step = 0
    for epoch in range(epochs_n):
        model.train()
        
        running_correct = 0
        running_total = 0
        
        for data in tqdm(train_loader, desc=f"Training: {epoch+1}/{epochs_n}", unit='batch'):
            global_step += 1
            x, y = data
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)
            loss_curve.append(loss.item())
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(prediction.data, 1)
            running_total += y.size(0)
            running_correct += (predicted == y).sum().item()
            
            if global_step % val_steps == 0:
                train_accuracy = running_correct / running_total
                
                val_accuracy = get_accuracy(model, val_loader)
                
                train_accuracy_curve.append(train_accuracy)
                val_accuracy_curve.append(val_accuracy)
                
                if val_accuracy > max_val_accuracy:
                    max_val_accuracy = val_accuracy
                    max_val_accuracy_epoch = epoch
                    if best_model_path is not None:
                        torch.save(model.state_dict(), best_model_path)
                
                model.train()
                
                running_correct = 0
                running_total = 0

        if scheduler is not None:
            scheduler.step()

    print(f"Finish training, max val accuracy: {max_val_accuracy}, at epoch: {max_val_accuracy_epoch}")
    return loss_curve, train_accuracy_curve, val_accuracy_curve, max_val_accuracy, max_val_accuracy_epoch


def visualize(vgg_a_train_res, vgg_bn_train_res, val_steps=200):
    steps = np.arange(1, len(vgg_a_train_res[1]) + 1) * val_steps
    plt.style.use('ggplot')
    
    # 1. Accuracy Curve
    plt.figure(figsize=(7, 5), dpi=500)
    plt.plot(steps, vgg_a_train_res[1], 'g-', label='Training: Standard VGG', linewidth=1.5)
    plt.plot(steps, vgg_a_train_res[2], 'g:', label='Validation: Standard VGG', linewidth=1.5)
    plt.plot(steps, vgg_bn_train_res[1], 'r-', label='Training: VGG with BatchNorm', linewidth=1.5)
    plt.plot(steps, vgg_bn_train_res[2], 'r:', label='Validation: VGG with BatchNorm', linewidth=1.5)
    plt.title('Accuracy Curve Comparison')
    plt.xlabel('Iterations')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'Comparison_acc.pdf'))
    plt.close()
    
    # 2. Loss Curve
    plt.figure(figsize=(7, 5), dpi=500)
    plt.plot(np.arange(1, len(vgg_a_train_res[0]) + 1), vgg_a_train_res[0], 'g-', label='Standard VGG', linewidth=1.5)
    plt.plot(np.arange(1, len(vgg_bn_train_res[0]) + 1), vgg_bn_train_res[0], 'r-', label='VGG with BatchNorm', linewidth=1.5)
    plt.title('Loss Curve Comparison')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'Comparison_loss.pdf'))
    plt.close()

    print(f"### Visualization saved at {output_dir}")


if __name__ == "__main__":
    VAL_STEPS = 100
    
    print("### Round 1: VGG_A")
    vgg_a_model = VGG_A()
    vgg_a_model.to(device)
    vgg_a_optimizer = torch.optim.Adam(vgg_a_model.parameters(), lr=learning_rate)
    vgg_a_criterion = nn.CrossEntropyLoss()
    vgg_a_best_model_path = os.path.join(output_dir, 'vgg_a_best_model.pth')
    
    vgg_a_train_res = train(
        model=vgg_a_model,
        optimizer=vgg_a_optimizer,
        criterion=vgg_a_criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs_n=max_epochs,
        best_model_path=vgg_a_best_model_path,
        val_steps=VAL_STEPS
    )
    
    print("### Round 2: VGG_A_BatchNorm")
    vgg_bn_model = VGG_A_BatchNorm()
    vgg_bn_model.to(device)
    vgg_bn_optimizer = torch.optim.Adam(vgg_bn_model.parameters(), lr=learning_rate)
    vgg_bn_criterion = nn.CrossEntropyLoss()
    vgg_bn_best_model_path = os.path.join(output_dir, 'vgg_bn_best_model.pth')
    
    vgg_bn_train_res = train(
        model=vgg_bn_model,
        optimizer=vgg_bn_optimizer,
        criterion=vgg_bn_criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs_n=max_epochs,
        best_model_path=vgg_bn_best_model_path,
        val_steps=VAL_STEPS
    )

    visualize(vgg_a_train_res, vgg_bn_train_res, val_steps=VAL_STEPS)