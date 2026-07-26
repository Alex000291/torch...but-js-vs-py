"""
ResNet-18 Benchmark (PyTorch torch.compile)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import json, sys, time

def bench(fn, iters=30):
    for _ in range(15): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.has_downsample = (stride != 1 or in_ch != out_ch)
        if self.has_downsample:
            self.downsample_conv = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            self.downsample_bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        identity = x
        if self.has_downsample:
            identity = self.downsample_bn(self.downsample_conv(x))
        out = self.bn1(self.conv1(x))
        out = F.relu(out)
        out = self.bn2(self.conv2(out))
        out = out + identity
        return F.relu(out)

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1_0 = BasicBlock(64, 64, 1)
        self.layer1_1 = BasicBlock(64, 64, 1)
        self.layer2_0 = BasicBlock(64, 128, 2)
        self.layer2_1 = BasicBlock(128, 128, 1)
        self.layer3_0 = BasicBlock(128, 256, 2)
        self.layer3_1 = BasicBlock(256, 256, 1)
        self.layer4_0 = BasicBlock(256, 512, 2)
        self.layer4_1 = BasicBlock(512, 512, 1)
        self.fc = nn.Linear(512, 1000)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(x)
        x = self.layer1_0(x); x = self.layer1_1(x)
        x = self.layer2_0(x); x = self.layer2_1(x)
        x = self.layer3_0(x); x = self.layer3_1(x)
        x = self.layer4_0(x); x = self.layer4_1(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== ResNet-18 (PyTorch compile) ===\n", file=sys.stderr)

print("--- Training ---", file=sys.stderr)
for B in [1, 4, 8, 16]:
    model = ResNet18().cuda().train()
    model_c = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(B, 3, 224, 224, device='cuda')
    target = torch.randn(B, 1000, device='cuda')
    train_iters = 3 if B >= 16 else (5 if B >= 8 else 10)
    def train_step():
        optimizer.zero_grad()
        out = model_c(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, train_iters))

with open("results_py_compile.json", "w") as f:
    json.dump({"model": "ResNet-18", "framework": "PyTorch-compile", "results": results}, f, indent=2)
print("\nWrote results_py_compile.json", file=sys.stderr)
