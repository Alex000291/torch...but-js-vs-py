"""
VGG-11 Benchmark (PyTorch)
Architecture: 8 conv layers (64->128->256->256->512->512->512->512) with MaxPool + 3 FC layers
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

class VGG11(nn.Module):
    def __init__(self):
        super().__init__()
        # Block 1: Conv(3,64) + Pool
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        # Block 2: Conv(64,128) + Pool
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        # Block 3: Conv(128,256) + Conv(256,256) + Pool
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        # Block 4: Conv(256,512) + Conv(512,512) + Pool
        self.conv5 = nn.Conv2d(256, 512, 3, padding=1)
        self.conv6 = nn.Conv2d(512, 512, 3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        # Block 5: Conv(512,512) + Conv(512,512) + Pool
        self.conv7 = nn.Conv2d(512, 512, 3, padding=1)
        self.conv8 = nn.Conv2d(512, 512, 3, padding=1)
        self.pool5 = nn.MaxPool2d(2, 2)
        # Classifier
        self.fc1 = nn.Linear(512 * 7 * 7, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, 1000)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = torch.relu(self.conv3(x))
        x = self.pool3(torch.relu(self.conv4(x)))
        x = torch.relu(self.conv5(x))
        x = self.pool4(torch.relu(self.conv6(x)))
        x = torch.relu(self.conv7(x))
        x = self.pool5(torch.relu(self.conv8(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== VGG-11 (PyTorch) ===\n", file=sys.stderr)

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = VGG11().cuda().eval()
for B in [1, 4, 8, 16, 32]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(x), 10 if B >= 32 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = VGG11().cuda().train()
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
    json.dump({"model": "VGG-11", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
