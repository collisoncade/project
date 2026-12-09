import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

mps = torch.device("mps")

def load_data(X:int , batch: int, seed: int=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((X, X)),
        transforms.ToTensor()
    ])

    dataset = datasets.ImageFolder(
        root='MRIDataset/',
        transform=transform
    )
    
    # train_size = int(0.7 * len(dataset))
    # validation_size = int(0.3 * len(dataset))
    # test_size = len(dataset) - (train_size + validation_size)
    
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size

    trainset, testset = random_split(
        dataset, [train_size, test_size]
    )

    trainloader = DataLoader(
        trainset,
        batch_size=batch,
        shuffle=True
    )
    
    testloader = DataLoader(
        testset,
        batch_size=batch,
        shuffle=True
    )
    
    return trainloader, testloader

def train(net, trainloader, lr, num_epochs=2, device="mps"):
    device = torch.device(device)
    net = net.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    
    for epoch in range(num_epochs):
        net.train()
        total, correct = 0, 0
        
        # for images, labels in tqdm(trainloader, desc='Epoch ' + str(epoch), unit='b'):
        for images, labels in trainloader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = net(images)
            
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
                
    return (100 * correct) / total
        
def test(net, testloader, device="mps"):
    device = torch.device(device)
    net = net.to(device)
    net.eval()
    
    correct, total = 0, 0
    with torch.no_grad():
        # for images, labels in tqdm(testloader, desc='Test', unit='b'):
        for images, labels in testloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = net(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    return (100 * correct) / total