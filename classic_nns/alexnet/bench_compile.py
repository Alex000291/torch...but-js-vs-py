"""
AlexNet Benchmark (PyTorch torch.compile)
Same architecture as bench_eager.py, wrapped with torch.compile.
"""
import torch
import torch.nn as nn
import json, sys, time

def bench(fn, iters=30):
    # Long warmup for torch.compile JIT
    for _ in range(15): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 11, stride=4, padding=2)
        self.pool1 = nn.MaxPool2d(3, 2)
        self.conv2 = nn.Conv2d(64, 192, 5, padding=2)
        self.pool2 = nn.MaxPool2d(3, 2)
        self.conv3 = nn.Conv2d(192, 384, 3, padding=1)
        self.conv4 = nn.Conv2d(384, 256, 3, padding=1)
        self.conv5 = nn.Conv2d(256, 256, 3, padding=1)
        self.pool3 = nn.MaxPool2d(3, 2)
        self.fc1 = nn.Linear(256 * 6 * 6, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, 1000)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = self.pool3(torch.relu(self.conv5(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== AlexNet (PyTorch compile) ===\n", file=sys.stderr)

print("--- Training ---", file=sys.stderr)
for B in [1, 4, 8, 16, 32]:
    model = AlexNet().cuda().train()
    model_c = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(B, 3, 224, 224, device='cuda')
    target = torch.randn(B, 1000, device='cuda')
    def train_step():
        optimizer.zero_grad()
        out = model_c(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, 5 if B >= 32 else 10))

with open("results_py_compile.json", "w") as f:
    json.dump({"model": "AlexNet", "framework": "PyTorch-compile", "results": results}, f, indent=2)
print("\nWrote results_py_compile.json", file=sys.stderr)
