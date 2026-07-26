"""
NiN Benchmark (PyTorch torch.compile)
"""
import torch
import torch.nn as nn
import json, sys, time

def bench(fn, iters=30):
    for _ in range(15): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

class NiN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 96, 11, stride=4, padding=1)
        self.mlp1_1 = nn.Conv2d(96, 96, 1)
        self.mlp1_2 = nn.Conv2d(96, 96, 1)
        self.pool1 = nn.MaxPool2d(3, 2)
        self.conv2 = nn.Conv2d(96, 256, 5, padding=2)
        self.mlp2_1 = nn.Conv2d(256, 256, 1)
        self.mlp2_2 = nn.Conv2d(256, 256, 1)
        self.pool2 = nn.MaxPool2d(3, 2)
        self.conv3 = nn.Conv2d(256, 384, 3, padding=1)
        self.mlp3_1 = nn.Conv2d(384, 384, 1)
        self.mlp3_2 = nn.Conv2d(384, 1000, 1)
        self.pool3 = nn.MaxPool2d(3, 2)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.mlp1_1(x))
        x = self.pool1(torch.relu(self.mlp1_2(x)))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.mlp2_1(x))
        x = self.pool2(torch.relu(self.mlp2_2(x)))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.mlp3_1(x))
        x = self.pool3(torch.relu(self.mlp3_2(x)))
        x = x.mean([2, 3])
        return x

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== NiN (PyTorch compile) ===\n", file=sys.stderr)

print("--- Training ---", file=sys.stderr)
for B in [1, 4, 8, 16, 32]:
    model = NiN().cuda().train()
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
    json.dump({"model": "NiN", "framework": "PyTorch-compile", "results": results}, f, indent=2)
print("\nWrote results_py_compile.json", file=sys.stderr)
