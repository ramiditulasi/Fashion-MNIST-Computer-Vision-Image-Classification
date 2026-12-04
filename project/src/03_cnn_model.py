import torch.nn as nn

class Net(nn.Module):
    def __init__(s, w=32, p=0.3):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(1, w), blk(w, 2 * w), nn.Conv2d(2 * w, 4 * w, 3, padding=1), nn.BatchNorm2d(4 * w), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        s.c = nn.Sequential(nn.Flatten(), nn.Dropout(p), nn.Linear(4 * w, 10))
    def forward(s, x): return s.c(s.f(x))

