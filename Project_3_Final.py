import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import torch.nn.functional as F
from adabelief_pytorch import AdaBelief
from ranger_adabelief import RangerAdaBelief
from torch.utils.data import DataLoader, random_split

#Makes sure the cuda cores are used if available,.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#Initiating matrices and epoch variables for the graphs.
start_epoch = 0
training_loss_arr = []
validation_loss_arr = []
accuracy = []
train_accuracy = []
stop_epoch = 0

#Transforms for the training datat with unused ones commented out while switches were tested.
training_transform = transforms.Compose([#transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
                                         transforms.RandomHorizontalFlip(p=0.5),
                                         transforms.RandomCrop(32, padding=4),
                                         #transforms.RandomGrayscale(p=0.1),
                                         transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.1),
                                         transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                                         #transforms.GaussianBlur(kernel_size=3, sigma=(0.1,2.0)),
                                         #transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),  
                                         transforms.RandomRotation(10),
                                         transforms.ToTensor(),
                                         #transforms.RandomErasing(p=0.1, scale=(0.02, 0.1), ratio=(0.3, 3.3)),
                                         transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                                        ])

#Validation normalization only.
validation_transform = transforms.Compose([transforms.ToTensor(), 
                                           transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                                          ])

#Creates the full trainset data
full_trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=None)
#Creates the full testset data using validation transformation
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=validation_transform)

#Splits the trainset into another validation trasnforms with a randonm split, and makes validation set use correct transforms.
train_size = int(0.9 * len(full_trainset)) 
val_size = len(full_trainset) - train_size
trainset, valset = random_split(full_trainset, [train_size, val_size])
valset.dataset.transform = validation_transform
trainset.dataset.transform = training_transform

#Batch size changer
batch_size = 64
#Loads all the dataloaders
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
valloader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=2)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

#Creates the simple CNN
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        #Easy change variables for filters, fc layers, and dropout rates
        conv1_filters = 64
        conv2_filters = 128
        conv3_filters = 256
        conv4_filters = 512
        conv5_filters = 512

        fc1_layer = 5000
        fc2_layer = 5000
        fc3_layer = 1000
        fc4_layer = 1000

        dropout_conv1_rate = 0.2
        dropout_conv2_rate = 0.2
        dropout_conv3_rate = 0.2
        dropout_conv4_rate = 0.2
        dropout_conv5_rate = 0.2

        dropout_rate1 = 0.4
        dropout_rate2 = 0.5
        dropout_rate3 = 0.6
        dropout_rate4 = 0.7

        #Defines all the convolution layers
        self.conv1a = nn.Conv2d(3, conv1_filters, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(conv1_filters, conv1_filters, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(conv1_filters, conv2_filters, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(conv2_filters, conv2_filters, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(conv2_filters, conv3_filters, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(conv3_filters, conv3_filters, kernel_size=3, stride=1, padding=1)
        self.conv3c = nn.Conv2d(conv3_filters, conv3_filters, kernel_size=3, stride=1, padding=1)
        self.conv3d = nn.Conv2d(conv3_filters, conv3_filters, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(conv3_filters, conv4_filters, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(conv4_filters, conv4_filters, kernel_size=3, stride=1, padding=1)
        self.conv4c = nn.Conv2d(conv4_filters, conv4_filters, kernel_size=3, stride=1, padding=1)
        self.conv4d = nn.Conv2d(conv4_filters, conv4_filters, kernel_size=3, stride=1, padding=1)
        self.conv5a = nn.Conv2d(conv4_filters, conv5_filters, kernel_size=3, stride=1, padding=1)
        self.conv5b = nn.Conv2d(conv5_filters, conv5_filters, kernel_size=3, stride=1, padding=1)
        self.conv5c = nn.Conv2d(conv5_filters, conv5_filters, kernel_size=3, stride=1, padding=1)
        self.conv5d = nn.Conv2d(conv5_filters, conv5_filters, kernel_size=3, stride=1, padding=1)

        #Defines a max pool, an average pool, and the activation function
        self.pool1 = nn.MaxPool2d(2, 2)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.relu = nn.ELU(inplace=True)
        
        #Creates the conv dropout layers
        self.dropout_conv1 = nn.Dropout2d(dropout_conv1_rate)
        self.dropout_conv2 = nn.Dropout2d(dropout_conv2_rate)
        self.dropout_conv3 = nn.Dropout2d(dropout_conv3_rate)
        self.dropout_conv4 = nn.Dropout2d(dropout_conv4_rate)
        self.dropout_conv5 = nn.Dropout2d(dropout_conv5_rate)

        #Creates batch normalization layers
        self.conv1a_bn = nn.BatchNorm2d(conv1_filters)
        self.conv1b_bn = nn.BatchNorm2d(conv1_filters)
        self.conv2a_bn = nn.BatchNorm2d(conv2_filters)
        self.conv2b_bn = nn.BatchNorm2d(conv2_filters)
        self.conv3a_bn = nn.BatchNorm2d(conv3_filters)
        self.conv3b_bn = nn.BatchNorm2d(conv3_filters)
        self.conv3c_bn = nn.BatchNorm2d(conv3_filters)
        self.conv3d_bn = nn.BatchNorm2d(conv3_filters)
        self.conv4a_bn = nn.BatchNorm2d(conv4_filters)
        self.conv4b_bn = nn.BatchNorm2d(conv4_filters)
        self.conv4c_bn = nn.BatchNorm2d(conv4_filters)
        self.conv4d_bn = nn.BatchNorm2d(conv4_filters)
        self.conv5a_bn = nn.BatchNorm2d(conv5_filters)
        self.conv5b_bn = nn.BatchNorm2d(conv5_filters)
        self.conv5c_bn = nn.BatchNorm2d(conv5_filters)
        self.conv5d_bn = nn.BatchNorm2d(conv5_filters)

        #Creates the fc dropout layers
        self.dropout1 = nn.Dropout(dropout_rate1)
        self.dropout2 = nn.Dropout(dropout_rate2)
        self.dropout3 = nn.Dropout(dropout_rate3)
        self.dropout4 = nn.Dropout(dropout_rate4)

        #Creates the fully connected layers, fc4 unused
        self.fc1 = nn.Linear(conv5_filters, fc1_layer)
        self.fc2 = nn.Linear(fc1_layer, fc2_layer)
        self.fc3 = nn.Linear(fc2_layer, fc3_layer)
        self.fc4 = nn.Linear(fc3_layer, fc4_layer)
        self.fc5 = nn.Linear(fc4_layer, 10)

        #Creates unused normalization for FC layers
        self.fc1_bn = nn.BatchNorm1d(fc1_layer)
        self.fc2_bn = nn.BatchNorm1d(fc2_layer)
        self.fc3_bn = nn.BatchNorm1d(fc3_layer)
        self.fc4_bn = nn.BatchNorm1d(fc4_layer)
        self.fc5_bn = nn.BatchNorm1d(10)



    def forward(self, x):

        #Block One
        x = self.conv1a(x)
        x = self.conv1a_bn(x)
        x = self.relu(x)
        x = self.dropout_conv1(x)
        x = self.conv1b(x)
        x = self.conv1b_bn(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout_conv1(x)

        #Block Two
        x = self.conv2a(x)
        x = self.conv2a_bn(x)
        x = self.relu(x)
        x = self.dropout_conv2(x)
        x = self.conv2b(x)
        x = self.conv2b_bn(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout_conv2(x)

        #Block Three
        x = self.conv3a(x)
        x = self.conv3a_bn(x)
        x = self.relu(x)
        x = self.dropout_conv2(x)
        x = self.conv3b(x)
        x = self.conv3b_bn(x)
        x = self.relu(x)
        x = self.dropout_conv2(x)
        x = self.conv3c(x)
        x = self.conv3c_bn(x)
        x = self.relu(x)
        x = self.dropout_conv2(x)
        x = self.conv3d(x)
        x = self.conv3d_bn(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout_conv3(x)

        #Block Four
        x = self.conv4a(x)
        x = self.conv4a_bn(x)
        x = self.relu(x)
        x = self.dropout_conv3(x)
        x = self.conv4b(x)
        x = self.conv4b_bn(x)
        x = self.relu(x)
        x = self.dropout_conv3(x)
        x = self.conv4c(x)
        x = self.conv4c_bn(x)
        x = self.relu(x)
        x = self.dropout_conv3(x)
        x = self.conv4d(x)
        x = self.conv4d_bn(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout_conv4(x)

        #Block Five
        x = self.conv5a(x)
        x = self.conv5a_bn(x)
        x = self.relu(x)
        x = self.dropout_conv4(x)
        x = self.conv5b(x)
        x = self.conv5b_bn(x)
        x = self.relu(x)
        x = self.dropout_conv4(x)
        x = self.conv5c(x)
        x = self.conv5c_bn(x)
        x = self.relu(x)
        x = self.dropout_conv4(x)
        x = self.conv5d(x)
        x = self.conv5d_bn(x)
        x = self.relu(x)
        x = self.pool2(x)
        x = self.dropout_conv5(x)

        #Flattens the image
        x = x.view(x.size(0), -1)

        #FC Layer 1
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        #FC Layer 2
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout2(x)

        #FC Layer 3
        x = self.fc3(x)
        x = self.relu(x)
        x = self.dropout3(x)

        #FC Layer 4(5)
        x = self.fc5(x)
        return x
model = CNN().to(device)

#Creates an early stopping class to save the model state and end the training if limits are detected
class EarlyStopping:
    def __init__(self, patience, overfit_patience, min_delta, path, path2):
        self.patience = patience
        self.overfit_patience = overfit_patience
        self.min_delta = min_delta
        self.best_loss = None
        self.counter = 0
        self.overfit_counter = 0
        self.early_stop = False
        self.path = path
        self.pathfit = path2

    def __call__(self, val_loss, train_loss, model):
        saved = 0
        saved_fit = 0
        #Initiates best loss on first training
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
            saved = 1
        #If the validation loss has improved enough saves a checkpoint for loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
            saved = 1
            #If the validation loss is also lower than training loss, saves a fit model checkpoint
            if val_loss < train_loss:
                self.save_checkpoint2(model)
                saved_fit = 1
        #Ups counters if no improvement is detected for loss or overfitting, and triggers early stopping if limits reached
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        if train_loss < val_loss:
            self.overfit_counter += 1
        else:
            self.overfit_counter = 0
        if self.overfit_counter >= self.overfit_patience:
            self.early_stop = True
        return saved, saved_fit

#Defines the two save functions for different checkpoints
    def save_checkpoint(self, model):
        torch.save(model.state_dict(), self.path)
        print(f'Model saved with validation loss: {self.best_loss:.4f}')
    def save_checkpoint2(self, model):
        torch.save(model.state_dict(), self.pathfit)
        print(f'Model saved with validation loss and no overfitting: {self.best_loss:.4f}')

#Initiates the loss function, optimizer, scheduler, and early stopping checker
criterion = nn.CrossEntropyLoss()
belief_optimizer = AdaBelief(model.parameters(), lr = 0.001, weight_decay = 0.01, betas=(0.9,0.99), eps=1e-8, weight_decouple=True, rectify=True)
restart_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(belief_optimizer, T_0=len(trainloader), T_mult=2)
early_stopping = EarlyStopping(patience=1000, overfit_patience=200, min_delta=0.002, path='best_model7.pth', path2='best_model7f.pth')


optimizer = belief_optimizer
scheduler = restart_scheduler
loaded = 0

#Starts training with input epoch limit
total_epoch = 500
if start_epoch < total_epoch - 1:
    for epoch in range(start_epoch + loaded, total_epoch):
        #Start of training per epoch
        model.train()
        running_loss = 0
        correct = 0
        total = 0
        for i, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            running_loss += loss.item()
            scheduler.step()
        #Saves accuracy and loss in arrays for plotting
        train_accuracy.append(100*correct/total)
        trainacc = 100*correct/total
        training_loss_arr.append(running_loss/len(trainloader))
        #Start of evaluation per epoch
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in valloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            train_loss = running_loss / len(trainloader)
            val_loss /= len(valloader)
            validation_loss_arr.append(val_loss)
            accuracy.append(100*correct/total)
            saved, saved_fit = early_stopping(val_loss, train_loss, model)
            if saved == 1:
                stop_epoch = epoch
            if saved_fit == 1:
                fit_epoch = epoch
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break
        #Prints out losses, accuracies, and current learning rate every epoch
        print(f"Epoch [{epoch + 1}/{total_epoch}], Loss: {running_loss / len(trainloader):.4f}, "f"Val Loss: {val_loss:.4f}, Accuracy: {trainacc:.2f}%, Val Acc {100 * correct / total:.2f}%, LR: {scheduler.get_last_lr()[0]:.6f}")

        #For every 50 epochs, create a graph of the progress on loss and accuracy
        if (epoch  + 1) % 50 == 0 and epoch > 0:
            training_loss_arr_cut = training_loss_arr[stop_epoch:stop_epoch + 1]
            validation_loss_arr_cut = validation_loss_arr[stop_epoch:stop_epoch + 1]
            train_accuracy_cut = train_accuracy[stop_epoch:stop_epoch + 1]
            accuracy_cut = accuracy[stop_epoch:stop_epoch + 1]
            training_loss_arr_cut2 = training_loss_arr[fit_epoch:fit_epoch + 1]
            validation_loss_arr_cut2 = validation_loss_arr[fit_epoch:fit_epoch + 1]
            train_accuracy_cut2 = train_accuracy[fit_epoch:fit_epoch + 1]
            accuracy_cut2 = accuracy[fit_epoch:fit_epoch + 1]

            plt.plot(range(stop_epoch + 1, stop_epoch +2), training_loss_arr_cut, marker='o', label='Low Epoch', color='red')
            plt.plot(range(stop_epoch + 1, stop_epoch +2), validation_loss_arr_cut, marker='o', color='red')
            plt.plot(range(fit_epoch + 1, fit_epoch +2), training_loss_arr_cut2, marker='o', label='Fit Epoch', color='green')
            plt.plot(range(fit_epoch + 1, fit_epoch +2), validation_loss_arr_cut2, marker='o', color='green')
            plt.plot(range(1, len(training_loss_arr) +1), training_loss_arr, label='Training Loss', color='blue')
            plt.plot(range(1, len(validation_loss_arr) +1), validation_loss_arr, label='Validation Loss', color='orange')
            plt.title('Loss vs. Epoch')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.ylim(0,2)
            plt.grid(True)
            plt.legend()
            plt.savefig(f'plot7-1-{epoch + 1}.png')
            plt.close()

            plt.plot(range(stop_epoch + 1, stop_epoch +2), train_accuracy_cut, marker='o', label='Low Epoch', color='red')
            plt.plot(range(stop_epoch + 1, stop_epoch +2), accuracy_cut, marker='o', color='red')
            plt.plot(range(fit_epoch + 1, fit_epoch +2), train_accuracy_cut2, marker='o', label='Fit Epoch', color='green')
            plt.plot(range(fit_epoch + 1, fit_epoch +2), accuracy_cut2, marker='o', color='green')
            plt.plot(range(1, len(train_accuracy) +1), train_accuracy, label='Training Accuracy', color='blue')
            plt.plot(range(1, len(accuracy) +1), accuracy, label='Validation Accuracy', color='orange')
            plt.title('Accuracy vs. Epoch')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.ylim(0,100)
            plt.yticks(range(0, 101, 10))
            plt.grid(True)
            plt.legend()
            plt.savefig(f'plot7-2-{epoch + 1}.png')
            plt.close()

#Final testing on test data for the model with the best loss
model.load_state_dict(torch.load('best_model7.pth'))
correct = 0
total = 0
model.eval()
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        scores = torch.softmax(outputs, dim=1)
print(f'Accuracy on loss test: {100 * correct / total:.2f}%')
print(f'Correct: {correct} Incorrect: {total - correct} Total: {total} ')

#Final testing on test data for the model with the best fit and low loss
model.load_state_dict(torch.load('best_model7f.pth'))
correct = 0
total = 0
model.eval()
with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        scores = torch.softmax(outputs, dim=1)
print(f'Accuracy on fit test: {100 * correct / total:.2f}%')
print(f'Correct: {correct} Incorrect: {total - correct} Total: {total} ')

#Makes sure the final epoch's progress is graphed and saved
training_loss_arr_cut = training_loss_arr[stop_epoch:stop_epoch + 1]
validation_loss_arr_cut = validation_loss_arr[stop_epoch:stop_epoch + 1]
train_accuracy_cut = train_accuracy[stop_epoch:stop_epoch + 1]
accuracy_cut = accuracy[stop_epoch:stop_epoch + 1]
training_loss_arr_cut2 = training_loss_arr[fit_epoch:fit_epoch + 1]
validation_loss_arr_cut2 = validation_loss_arr[fit_epoch:fit_epoch + 1]
train_accuracy_cut2 = train_accuracy[fit_epoch:fit_epoch + 1]
accuracy_cut2 = accuracy[fit_epoch:fit_epoch + 1]

plt.plot(range(stop_epoch + 1, stop_epoch +2), training_loss_arr_cut, marker='o', label='Low Epoch', color='red')
plt.plot(range(stop_epoch + 1, stop_epoch +2), validation_loss_arr_cut, marker='o', color='red')
plt.plot(range(fit_epoch + 1, fit_epoch +2), training_loss_arr_cut2, marker='o', label='Fit Epoch', color='green')
plt.plot(range(fit_epoch + 1, fit_epoch +2), validation_loss_arr_cut2, marker='o', color='green')
plt.plot(range(1, len(training_loss_arr) +1), training_loss_arr, label='Training Loss', color='blue')
plt.plot(range(1, len(validation_loss_arr) +1), validation_loss_arr, label='Validation Loss', color='orange')
plt.title('Loss vs. Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.ylim(0,2)
plt.grid(True)
plt.legend()
plt.savefig(f'plot7-1-{epoch + 1}.png')
plt.close()

plt.plot(range(stop_epoch + 1, stop_epoch +2), train_accuracy_cut, marker='o', label='Low Epoch', color='red')
plt.plot(range(stop_epoch + 1, stop_epoch +2), accuracy_cut, marker='o', color='red')
plt.plot(range(fit_epoch + 1, fit_epoch +2), train_accuracy_cut2, marker='o', label='Fit Epoch', color='green')
plt.plot(range(fit_epoch + 1, fit_epoch +2), accuracy_cut2, marker='o', color='green')
plt.plot(range(1, len(train_accuracy) +1), train_accuracy, label='Training Accuracy', color='blue')
plt.plot(range(1, len(accuracy) +1), accuracy, label='Validation Accuracy', color='orange')
plt.title('Accuracy vs. Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim(0,100)
plt.yticks(range(0, 101, 10))
plt.grid(True)
plt.legend()
plt.savefig(f'plot7-2-{epoch + 1}.png')
plt.close()






