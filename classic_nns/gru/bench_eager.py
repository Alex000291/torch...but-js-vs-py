"""
GRU Benchmark (PyTorch)
Architecture: nn.GRU(input_size, hidden_size) + Linear classifier
Input: [B, seq_len, input_size], Hidden: hidden_size
Config: input_size=128, hidden_size=256, num_layers=1, batch_first=True, seq_len=32, output_size=10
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

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [B, seq_len, input_size]
        out, h_n = self.gru(x)  # h_n: [num_layers, B, hidden]
        return self.fc(h_n.squeeze(0))

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== GRU (PyTorch) ===\n", file=sys.stderr)

input_size, hidden_size, seq_len, output_size = 128, 256, 32, 10

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = GRUModel(input_size, hidden_size, output_size).cuda().eval()
for B in [1, 8, 32, 64]:
    x = torch.randn(B, seq_len, input_size, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(x), 10 if B >= 64 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = GRUModel(input_size, hidden_size, output_size).cuda().train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for B in [1, 8, 32, 64]:
    x = torch.randn(B, seq_len, input_size, device='cuda')
    target = torch.randn(B, output_size, device='cuda')
    iters = 3 if B >= 64 else (5 if B >= 32 else 10)
    def train_step():
        optimizer.zero_grad()
        out = model(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, iters))

with open("results_py_eager.json", "w") as f:
    json.dump({"model": "GRU", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
