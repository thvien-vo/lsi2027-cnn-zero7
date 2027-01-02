"""Teacher networks of the R3 training: ResNet-18 and ResNet-34 for 32 x 32 images and the four classes.

The training scripts import this file. The checkpoints teacher_r18_w64_95k.pt and
teacher2_resnet34_w64_95k_pet.pt are not in the repository (*.pt is ignored); they belong in
data/r3_kit/teachers/. Input: RGB float in 0..1, N x 3 x 32 x 32. The teachers run on the PC only.
"""
import torch
import torch.nn.functional as F
from torch import nn

MEAN = (0.4926, 0.4669, 0.4071)
STD = (0.2426, 0.2374, 0.2438)
LAYOUT = {"resnet": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3)}     # blocks per stage


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ResNet(nn.Module):
    def __init__(self, arch="resnet", width=64, n_cls=4):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        layers, cin = [], width
        for stage, count in enumerate(LAYOUT[arch]):
            cout = width << stage
            for block in range(count):
                layers.append(Block(cin, cout, 2 if stage > 0 and block == 0 else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, n_cls)

    def forward(self, x):
        x = self.layers(self.stem((x - self.mean) / self.std))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def load_teacher(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ResNet(ck["arch"], ck.get("width", 64))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval().requires_grad_(False)
