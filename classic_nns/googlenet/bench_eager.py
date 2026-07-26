"""
GoogLeNet (Inception v1) Benchmark (PyTorch)
Simplified Inception blocks with 4 branches: 1x1, 3x3 (1x1 reduce), 5x5 (1x1 reduce), maxpool+1x1
Input: [B, 3, 224, 224], Output: 1000
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import json, sys, time

def bench(fn, iters=30):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us

class InceptionBlock(nn.Module):
    def __init__(self, in_ch, out_1x1, out_3x3_reduce, out_3x3, out_5x5_reduce, out_5x5, out_pool):
        super().__init__()
        # Branch 1: 1x1 conv
        self.b1 = nn.Conv2d(in_ch, out_1x1, 1)
        # Branch 2: 1x1 reduce -> 3x3
        self.b2_reduce = nn.Conv2d(in_ch, out_3x3_reduce, 1)
        self.b2 = nn.Conv2d(out_3x3_reduce, out_3x3, 3, padding=1)
        # Branch 3: 1x1 reduce -> 5x5
        self.b3_reduce = nn.Conv2d(in_ch, out_5x5_reduce, 1)
        self.b3 = nn.Conv2d(out_5x5_reduce, out_5x5, 5, padding=2)
        # Branch 4: maxpool -> 1x1
        self.b4_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.b4 = nn.Conv2d(in_ch, out_pool, 1)

    def forward(self, x):
        b1 = self.b1(x)
        b2 = self.b2(F.relu(self.b2_reduce(x)))
        b3 = self.b3(F.relu(self.b3_reduce(x)))
        b4 = self.b4(self.b4_pool(x))
        return torch.cat([b1, b2, b3, b4], dim=1)

class GoogLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Stem
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3)
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 192, 3, padding=1)
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)

        # Inception 3a: 192 -> 256
        self.inc3a = InceptionBlock(192, 64, 96, 128, 16, 32, 32)
        # Inception 3b: 256 -> 480
        self.inc3b = InceptionBlock(256, 128, 128, 192, 32, 96, 64)
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)

        # Inception 4a: 480 -> 512
        self.inc4a = InceptionBlock(480, 192, 96, 208, 16, 48, 64)
        # Inception 4b: 512 -> 512
        self.inc4b = InceptionBlock(512, 160, 112, 224, 24, 64, 64)
        # Inception 4c: 512 -> 512
        self.inc4c = InceptionBlock(512, 128, 128, 256, 24, 64, 64)
        # Inception 4d: 512 -> 528
        self.inc4d = InceptionBlock(512, 112, 144, 288, 32, 64, 64)
        # Inception 4e: 528 -> 832
        self.inc4e = InceptionBlock(528, 256, 160, 320, 32, 128, 128)
        self.pool4 = nn.MaxPool2d(3, stride=2, padding=1)

        # Inception 5a: 832 -> 832
        self.inc5a = InceptionBlock(832, 256, 160, 320, 32, 128, 128)
        # Inception 5b: 832 -> 1024
        self.inc5b = InceptionBlock(832, 384, 192, 384, 48, 128, 128)

        # Global avg pool -> FC
        self.fc = nn.Linear(1024, 1000)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.inc3a(x)
        x = self.inc3b(x)
        x = self.pool3(x)
        x = self.inc4a(x)
        x = self.inc4b(x)
        x = self.inc4c(x)
        x = self.inc4d(x)
        x = self.inc4e(x)
        x = self.pool4(x)
        x = self.inc5a(x)
        x = self.inc5b(x)
        # Global average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== GoogLeNet (PyTorch) ===\n", file=sys.stderr)

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = GoogLeNet().cuda().eval()
for B in [1, 4, 8, 16]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(x), 10 if B >= 16 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = GoogLeNet().cuda().train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for B in [1, 4, 8, 16]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    target = torch.randn(B, 1000, device='cuda')
    train_iters = 3 if B >= 16 else (5 if B >= 8 else 10)
    def train_step():
        optimizer.zero_grad()
        out = model(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, train_iters))

with open("results_py_eager.json", "w") as f:
    json.dump({"model": "GoogLeNet", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
