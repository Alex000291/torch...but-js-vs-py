"""
PyTorch Benchmark — operator-level + model-level perf
Run: python bench.py
Compare with: node bench.js
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys

device = torch.device('cuda')

# ===================== Helpers =====================

def warmup(fn, n=5):
    for _ in range(n):
        fn()
    torch.cuda.synchronize()

def bench(name, fn, iters=100):
    warmup(fn, 5)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) * 1000  # ms
    avg = elapsed / iters
    return {"name": name, "avg_ms": avg, "total_ms": elapsed, "iters": iters}

def fmt(ms):
    if ms < 1:
        return f"{ms*1000:.1f} us"
    if ms < 1000:
        return f"{ms:.2f} ms"
    return f"{ms/1000:.2f} s"

def print_result(r):
    print(f"  {r['name']:<40} {fmt(r['avg_ms']):>12}  ({r['iters']} iters, total {fmt(r['total_ms'])})")

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print("="*60)

# ===================== Op Benchmarks =====================

def bench_ops():
    section("Operator Benchmarks")

    # --- Unary ---
    print("\n--- Unary Ops (1M elements) ---")
    x = torch.randn(1024, 1024, device=device)
    results = []
    for name, fn in [
        ("exp", lambda: torch.exp(x)),
        ("log", lambda: torch.log(x)),
        ("sqrt", lambda: torch.sqrt(x)),
        ("sin", lambda: torch.sin(x)),
        ("cos", lambda: torch.cos(x)),
        ("sigmoid", lambda: torch.sigmoid(x)),
        ("tanh", lambda: torch.tanh(x)),
        ("relu", lambda: F.relu(x)),
        ("silu", lambda: F.silu(x)),
        ("gelu", lambda: F.gelu(x)),
    ]:
        results.append(bench(f"unary.{name} [1024x1024]", fn))
    for r in results: print_result(r)

    # --- Binary ---
    print("\n--- Binary Ops (1M elements) ---")
    a = torch.randn(1024, 1024, device=device)
    b = torch.randn(1024, 1024, device=device)
    results = []
    for name, fn in [
        ("add", lambda: a + b),
        ("sub", lambda: a - b),
        ("mul", lambda: a * b),
        ("div", lambda: a / b),
        ("pow", lambda: a.pow(b)),
    ]:
        results.append(bench(f"binary.{name} [1024x1024]", fn))
    for r in results: print_result(r)

    # --- Reduce ---
    print("\n--- Reduce Ops ---")
    results = []
    results.append(bench("sum [1024x1024] dim=1", lambda: x.sum(dim=1)))
    results.append(bench("mean [1024x1024] dim=1", lambda: x.mean(dim=1)))
    results.append(bench("max [1024x1024] dim=1", lambda: x.max(dim=1)))
    results.append(bench("min [1024x1024] dim=1", lambda: x.min(dim=1)))
    for r in results: print_result(r)

    # --- Matmul ---
    print("\n--- Matmul ---")
    results = []
    for M, K, N in [(256,256,256), (512,512,512), (1024,1024,1024)]:
        am = torch.randn(M, K, device=device)
        bm = torch.randn(K, N, device=device)
        it = 20 if M >= 1024 else 50
        results.append(bench(f"matmul [{M}x{K}] @ [{K}x{N}]", lambda a=am, b=bm: a @ b, it))
    # BMM
    abmm = torch.randn(16, 64, 64, device=device)
    bbmm = torch.randn(16, 64, 64, device=device)
    results.append(bench("bmm [16x64x64]", lambda: torch.bmm(abmm, bbmm), 50))
    for r in results: print_result(r)

    # --- Conv1d ---
    print("\n--- Conv1d ---")
    results = []
    for B, Ci, L, Co, K in [(1,64,1024,128,3), (4,128,512,256,5), (16,32,4096,64,3)]:
        xi = torch.randn(B, Ci, L, device=device)
        conv = nn.Conv1d(Ci, Co, K, padding=K//2).to(device)
        results.append(bench(f"conv1d [{B},{Ci},{L}] k={K} -> {Co}", lambda c=conv, x=xi: c(x), 30))
    for r in results: print_result(r)

    # --- Conv2d ---
    print("\n--- Conv2d ---")
    results = []
    for B, Ci, H, W, Co, K in [(1,3,224,224,64,3), (1,64,56,56,128,3), (4,128,28,28,256,3)]:
        xi = torch.randn(B, Ci, H, W, device=device)
        conv = nn.Conv2d(Ci, Co, K, padding=1).to(device)
        results.append(bench(f"conv2d [{B},{Ci},{H}x{W}] k={K} -> {Co}", lambda c=conv, x=xi: c(x), 10))
    for r in results: print_result(r)

    # --- Embedding ---
    print("\n--- Embedding ---")
    results = []
    emb = nn.Embedding(10000, 256).to(device)
    idx = torch.randint(0, 10000, (512,), device=device)
    results.append(bench("embedding [10000x256] idx=512", lambda: emb(idx), 50))
    for r in results: print_result(r)

    # --- Pool ---
    print("\n--- Pool ---")
    results = []
    px = torch.randn(1, 64, 56, 56, device=device)
    results.append(bench("avgpool2d [1,64,56,56] k=2", lambda: F.avg_pool2d(px, 2), 30))
    for r in results: print_result(r)

    # --- Interpolate ---
    print("\n--- Interpolate ---")
    results = []
    intx = torch.randn(1, 64, 256, device=device)
    results.append(bench("interp1d nearest 256->512", lambda: F.interpolate(intx, 512, mode='nearest'), 50))
    results.append(bench("interp1d linear 256->512", lambda: F.interpolate(intx, 512, mode='linear'), 50))
    for r in results: print_result(r)


# ===================== Backward Benchmarks =====================

def bench_backward():
    section("Backward Pass Benchmarks")

    # Matmul backward
    print("\n--- Matmul backward ---")
    results = []
    for M, K, N in [(256,256,256), (512,512,512)]:
        a = torch.randn(M, K, device=device, requires_grad=True)
        b = torch.randn(K, N, device=device, requires_grad=True)
        def fn(a=a, b=b):
            c = a @ b
            c.sum().backward()
            a.grad = None; b.grad = None
        results.append(bench(f"matmul bwd [{M}x{K}]@[{K}x{N}]", fn, 20))
    for r in results: print_result(r)

    # Conv1d backward
    print("\n--- Conv1d backward ---")
    results = []
    conv = nn.Conv1d(64, 128, 3, padding=1).to(device)
    x = torch.randn(4, 64, 256, device=device, requires_grad=True)
    def fn_c1():
        out = conv(x)
        out.sum().backward()
        x.grad = None
        conv.zero_grad()
    results.append(bench("conv1d bwd [4,64,256]->128 k=3", fn_c1, 10))
    for r in results: print_result(r)

    # Conv2d backward
    print("\n--- Conv2d backward ---")
    results = []
    conv2 = nn.Conv2d(32, 64, 3, padding=1).to(device)
    x2 = torch.randn(2, 32, 28, 28, device=device, requires_grad=True)
    def fn_c2():
        out = conv2(x2)
        out.sum().backward()
        x2.grad = None
        conv2.zero_grad()
    results.append(bench("conv2d bwd [2,32,28x28]->64 k=3", fn_c2, 10))
    for r in results: print_result(r)

    # Linear backward
    print("\n--- Linear backward ---")
    results = []
    fc = nn.Linear(512, 256).to(device)
    xl = torch.randn(32, 512, device=device, requires_grad=True)
    def fn_l():
        out = fc(xl)
        out.sum().backward()
        xl.grad = None
        fc.zero_grad()
    results.append(bench("linear bwd [32,512]->256", fn_l, 20))
    for r in results: print_result(r)


# ===================== Model Benchmarks =====================

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.avg_pool2d(x, 2)  # 28->14
        x = F.relu(self.conv2(x))
        x = F.avg_pool2d(x, 2)  # 14->7
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def bench_models():
    section("Model Benchmarks (forward only, no_grad)")
    results = []

    # MLP forward
    print("\n--- MLP (784->512->256->10) ---")
    model = MLP().to(device).eval()
    with torch.no_grad():
        x32 = torch.randn(32, 784, device=device)
        results.append(bench("MLP forward B=32", lambda: model(x32), 50))
        x128 = torch.randn(128, 784, device=device)
        results.append(bench("MLP forward B=128", lambda: model(x128), 20))
    for r in results: print_result(r)

    # CNN forward
    print("\n--- SimpleCNN (MNIST) ---")
    results = []
    model = SimpleCNN().to(device).eval()
    with torch.no_grad():
        x1 = torch.randn(1, 1, 28, 28, device=device)
        results.append(bench("CNN forward B=1", lambda: model(x1), 50))
        x16 = torch.randn(16, 1, 28, 28, device=device)
        results.append(bench("CNN forward B=16", lambda: model(x16), 20))
    for r in results: print_result(r)

    # Training step
    section("Model Training Step (forward + backward + optimizer)")
    results = []
    print("\n--- MLP training step ---")
    model = MLP().to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(32, 784, device=device, requires_grad=False)
    target = torch.randn(32, 10, device=device)
    def fn_mlp():
        opt.zero_grad()
        out = model(x)
        loss = (out - target).pow(2).mean(dim=1).sum()
        loss.backward()
        opt.step()
    results.append(bench("MLP train step B=32", fn_mlp, 20))
    for r in results: print_result(r)

    print("\n--- CNN training step ---")
    results = []
    model = SimpleCNN().to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(4, 1, 28, 28, device=device, requires_grad=False)
    target = torch.randn(4, 10, device=device)
    def fn_cnn():
        opt.zero_grad()
        out = model(x)
        loss = (out - target).pow(2).mean(dim=1).sum()
        loss.backward()
        opt.step()
    results.append(bench("CNN train step B=4", fn_cnn, 10))
    for r in results: print_result(r)


# ===================== Transfer =====================

def bench_transfer():
    section("Host <-> Device Transfer")
    results = []
    import numpy as np
    for size in [1024, 1024*1024, 4*1024*1024]:
        label = f"{size//1024//1024}M" if size >= 1024*1024 else f"{size//1024}K"
        data = np.random.randn(size).astype(np.float32)
        results.append(bench(f"H->D {label} floats", lambda d=data: torch.from_numpy(d).to(device), 50))
    for size in [1024, 1024*1024, 4*1024*1024]:
        label = f"{size//1024//1024}M" if size >= 1024*1024 else f"{size//1024}K"
        t = torch.randn(size, device=device)
        results.append(bench(f"D->H {label} floats", lambda t=t: t.cpu().numpy(), 50))
    for r in results: print_result(r)


# ===================== Main =====================

def main():
    print("PyTorch Benchmark")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"Python: {sys.version.split()[0]}")

    bench_ops()
    bench_backward()
    bench_models()
    bench_transfer()

    print(f"\n{'='*60}")
    print("  Benchmark complete!")
    print("="*60)

if __name__ == "__main__":
    main()
