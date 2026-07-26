"""
Vanilla RNN Benchmark (PyTorch torch.compile)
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

class RNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, h_n = self.rnn(x)
        return self.fc(h_n.squeeze(0))

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== Vanilla RNN (PyTorch compile) ===\n", file=sys.stderr)

input_size, hidden_size, seq_len, output_size = 128, 256, 32, 10

print("--- Training ---", file=sys.stderr)
for B in [1, 8, 32, 64]:
    model = RNNModel(input_size, hidden_size, output_size).cuda().train()
    model_c = torch.compile(model, mode="reduce-overhead")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(B, seq_len, input_size, device='cuda')
    target = torch.randn(B, output_size, device='cuda')
    iters = 3 if B >= 64 else (5 if B >= 32 else 10)
    def train_step():
        optimizer.zero_grad()
        out = model_c(x)
        loss = (out - target).pow(2).mean(1).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, iters))

with open("results_py_compile.json", "w") as f:
    json.dump({"model": "Vanilla RNN", "framework": "PyTorch-compile", "results": results}, f, indent=2)
print("\nWrote results_py_compile.json", file=sys.stderr)
