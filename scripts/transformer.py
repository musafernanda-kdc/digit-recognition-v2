import torchvision.transforms as transforms

train_transforms = transforms.Compose([
    transforms.RandomRotation((10, 10)),
    transforms.CenterCrop(28),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
