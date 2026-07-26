"""
Network in Network (NiN) Benchmark (PyTorch)
Architecture: 3 NiN blocks (conv + 1x1 conv + 1x1 conv) with MaxPool, then global avg pool
Input: [B, 3, 224, 224], Output: 1000 classes
"""
import torch
import torch.nn as nn
import json, sys, time

def bench(fn, iters=30):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us

class NiN(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: Conv(3,96,11,s=4,p=1) + 1x1(96,96) + 1x1(96,96) + MaxPool(3,s=2)
        self.conv1 = nn.Conv2d(3, 96, 11, stride=4, padding=1)
        self.mlp1_1 = nn.Conv2d(96, 96, 1)
        self.mlp1_2 = nn.Conv2d(96, 96, 1)
        self.pool1 = nn.MaxPool2d(3, 2)
        # Block 2: Conv(96,256,5,p=2) + 1x1(256,256) + 1x1(256,256) + MaxPool(3,s=2)
        self.conv2 = nn.Conv2d(96, 256, 5, padding=2)
        self.mlp2_1 = nn.Conv2d(256, 256, 1)
        self.mlp2_2 = nn.Conv2d(256, 256, 1)
        self.pool2 = nn.MaxPool2d(3, 2)
        # Block 3: Conv(256,384,3,p=1) + 1x1(384,384) + 1x1(384,1000) + MaxPool(3,s=2)
        self.conv3 = nn.Conv2d(256, 384, 3, padding=1)
        self.mlp3_1 = nn.Conv2d(384, 384, 1)
        self.mlp3_2 = nn.Conv2d(384, 1000, 1)
        self.pool3 = nn.MaxPool2d(3, 2)

    def forward(self, x):
        # Block 1
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.mlp1_1(x))
        x = self.pool1(torch.relu(self.mlp1_2(x)))
        # Block 2
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.mlp2_1(x))
        x = self.pool2(torch.relu(self.mlp2_2(x)))
        # Block 3
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.mlp3_1(x))
        x = self.pool3(torch.relu(self.mlp3_2(x)))
        # Global average pooling
        x = x.mean([2, 3])  # [B, 1000]
        return x

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== Network in Network (PyTorch) ===\n", file=sys.stderr)

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = NiN().cuda().eval()
for B in [1, 4, 8, 16, 32]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(x), 10 if B >= 32 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = NiN().cuda().train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for B in [1, 4, 8, 16, 32]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    target = torch.randn(B, 1000, device='cuda')
    def train_step():
        optimizer.zero_grad()
        out = model(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, 5 if B >= 32 else 10))

with open("results_py_eager.json", "w") as f:
    json.dump({"model": "Network in Network", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
