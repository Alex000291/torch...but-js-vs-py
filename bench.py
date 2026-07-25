"""
PyTorch Benchmark — outputs JSON for visualization
Run: python bench.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import time, json, sys, os

device = torch.device('cuda')

def bench(fn, iters=100):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us

results = []
def add(section, label, us):
    results.append({"section": section, "label": label, "us": round(us, 1)})
    print(f"  {section} | {label}: {us:.1f} us", file=sys.stderr)

# === Unary scaling ===
print("--- Unary exp ---", file=sys.stderr)
for N in [256, 1024, 2048, 4096]:
    x = torch.randn(N, N, device=device)
    add("unary.exp", f"{N}x{N}", bench(lambda x=x: torch.exp(x), 30 if N > 2048 else 100))

# === Binary scaling ===
print("--- Binary add ---", file=sys.stderr)
for N in [256, 1024, 2048, 4096]:
    a = torch.randn(N, N, device=device)
    b = torch.randn(N, N, device=device)
    add("binary.add", f"{N}x{N}", bench(lambda a=a, b=b: a + b, 30 if N > 2048 else 100))

# === Matmul scaling ===
print("--- Matmul ---", file=sys.stderr)
for N in [256, 512, 1024, 2048, 4096]:
    a = torch.randn(N, N, device=device)
    b = torch.randn(N, N, device=device)
    it = 5 if N >= 4096 else 10 if N >= 2048 else 30
    add("matmul", f"{N}x{N}", bench(lambda a=a, b=b: a @ b, it))

# === Reduce scaling ===
print("--- Reduce sum ---", file=sys.stderr)
for N in [256, 1024, 2048, 4096]:
    x = torch.randn(N, N, device=device)
    add("reduce.sum", f"{N}x{N}", bench(lambda x=x: x.sum(dim=1), 100))

# === Conv2d scaling ===
print("--- Conv2d ---", file=sys.stderr)
for B, Ci, H, Co in [(1,3,224,64), (1,64,56,128), (4,128,28,256), (8,256,14,512)]:
    x = torch.randn(B, Ci, H, H, device=device)
    conv = nn.Conv2d(Ci, Co, 3, padding=1).to(device)
    add("conv2d k=3", f"[{B},{Ci},{H}x{H}]", bench(lambda c=conv, x=x: c(x), 10))

# === Model forward ===
print("--- Model forward ---", file=sys.stderr)
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)
    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

model = MLP().to(device).eval()
for B in [1, 32, 128, 512]:
    x = torch.randn(B, 784, device=device)
    with torch.no_grad():
        add("MLP fwd", f"B={B}", bench(lambda x=x: model(x), 10 if B >= 512 else 30))

# === Training step ===
print("--- Training step ---", file=sys.stderr)
model = MLP().to(device).train()
opt = torch.optim.Adam(model.parameters(), lr=0.001)
for B in [1, 32, 128, 512]:
    x = torch.randn(B, 784, device=device)
    target = torch.randn(B, 10, device=device)
    def step(x=x, t=target):
        opt.zero_grad()
        loss = (model(x) - t).pow(2).mean(dim=1).sum()
        loss.backward()
        opt.step()
    add("MLP train", f"B={B}", bench(step, 5 if B >= 512 else 15))

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_py.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print("\nWrote results_py.json", file=sys.stderr)
