"""
Seq2Seq Benchmark (PyTorch)
Architecture: Encoder-Decoder with GRU
  Encoder: nn.GRU(input_size, hidden_size)
  Decoder: nn.GRU(input_size, hidden_size) + nn.Linear(hidden_size, vocab_size)
Input: [B, enc_seq, input_size], Output: [B, dec_seq, vocab_size]
Config: input_size=64, hidden_size=128, enc_seq=20, dec_seq=20, vocab_size=100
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

class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)

    def forward(self, x):
        # x: [B, enc_seq, input_size]
        _, h_n = self.gru(x)  # h_n: [num_layers, B, hidden]
        return h_n

class Decoder(nn.Module):
    def __init__(self, input_size, hidden_size, vocab_size):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h0):
        # x: [B, dec_seq, input_size]
        # h0: [num_layers, B, hidden]
        output, _ = self.gru(x, h0)  # output: [B, dec_seq, hidden]
        B, dec_seq, hidden_size = output.shape
        logits = self.fc(output.reshape(B * dec_seq, hidden_size))
        return logits.reshape(B, dec_seq, -1)

class Seq2Seq(nn.Module):
    def __init__(self, input_size, hidden_size, vocab_size):
        super().__init__()
        self.encoder = Encoder(input_size, hidden_size)
        self.decoder = Decoder(input_size, hidden_size, vocab_size)

    def forward(self, src, tgt):
        h_n = self.encoder(src)
        return self.decoder(tgt, h_n)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== Seq2Seq (PyTorch) ===\n", file=sys.stderr)

input_size, hidden_size = 64, 128
enc_seq, dec_seq, vocab_size = 20, 20, 100

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = Seq2Seq(input_size, hidden_size, vocab_size).cuda().eval()
for B in [1, 8, 32]:
    src = torch.randn(B, enc_seq, input_size, device='cuda')
    tgt = torch.randn(B, dec_seq, input_size, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(src, tgt), 10 if B >= 32 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = Seq2Seq(input_size, hidden_size, vocab_size).cuda().train()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for B in [1, 8, 32]:
    src = torch.randn(B, enc_seq, input_size, device='cuda')
    tgt = torch.randn(B, dec_seq, input_size, device='cuda')
    target = torch.randn(B, dec_seq, vocab_size, device='cuda')
    iters = 5 if B >= 32 else 10
    def train_step():
        optimizer.zero_grad()
        out = model(src, tgt)
        loss = (out - target).pow(2).mean(2).sum()
        loss.backward()
        optimizer.step()
    add(f"train B={B}", bench(train_step, iters))

with open("results_py_eager.json", "w") as f:
    json.dump({"model": "Seq2Seq", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
