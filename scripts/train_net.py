import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from digit_recognizer_net import DigitRecognizer
from trainer import train_model
from evaluate import evaluate_model

train_dataloader, test_dataloader = get_dataloaders()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DigitRecognizer()
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_model(model, train_dataloader, criterion, optimizer, device=device, num_epochs=10)
evaluate_model(model, test_dataloader, criterion, device=device)

torch.save({
  'model_state_dict': model.state_dict(),
  'optimizer_state_dict': optimizer.state_dict(),
}, '../models/digit_recognizer.pth')