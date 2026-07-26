"""
DenseNet-121 (simplified) Benchmark (PyTorch)
Dense blocks with BN-ReLU-Conv pattern, transition layers with 1x1 conv + AvgPool2d
3 dense blocks with [6, 12, 8] layers, growth_rate=16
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

class DenseLayer(nn.Module):
    def __init__(self, in_ch, growth):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, 4 * growth, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth)
        self.conv2 = nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return out

class DenseBlock(nn.Module):
    def __init__(self, num_layers, in_ch, growth):
        super().__init__()
        self.num_layers = num_layers
        ch = in_ch
        for i in range(num_layers):
            setattr(self, f'layer{i}', DenseLayer(ch, growth))
            ch += growth

    def forward(self, x):
        features = [x]
        for i in range(self.num_layers):
            layer = getattr(self, f'layer{i}')
            new_feat = layer(torch.cat(features, dim=1))
            features.append(new_feat)
        return torch.cat(features, dim=1)

class Transition(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.pool = nn.AvgPool2d(2, 2)

    def forward(self, x):
        x = self.conv(F.relu(self.bn(x)))
        return self.pool(x)

class DenseNet121(nn.Module):
    def __init__(self):
        super().__init__()
        growth = 16
        block_config = [6, 12, 8]
        num_init = 64

        # Initial stem
        self.conv0 = nn.Conv2d(3, num_init, 7, stride=2, padding=3, bias=False)
        self.bn0 = nn.BatchNorm2d(num_init)
        self.pool0 = nn.MaxPool2d(3, stride=2, padding=1)

        # Dense blocks + transitions
        num_features = num_init
        for i in range(len(block_config)):
            setattr(self, f'dense{i}', DenseBlock(block_config[i], num_features, growth))
            num_features += block_config[i] * growth
            if i != len(block_config) - 1:
                out_ch = num_features // 2
                setattr(self, f'trans{i}', Transition(num_features, out_ch))
                num_features = out_ch

        # Final FC
        self.fc = nn.Linear(num_features, 1000)

    def forward(self, x):
        x = F.relu(self.bn0(self.conv0(x)))
        x = self.pool0(x)

        x = self.dense0(x)
        x = self.trans0(x)
        x = self.dense1(x)
        x = self.trans1(x)
        x = self.dense2(x)

        # Global average pooling
        x = F.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)

results = []
def add(label, us):
    results.append({"label": label, "us": round(us, 1)})
    print(f"  {label}: {us:.1f} us", file=sys.stderr)

print("=== DenseNet-121 (PyTorch) ===\n", file=sys.stderr)

# Forward
print("--- Forward ---", file=sys.stderr)
model_fwd = DenseNet121().cuda().eval()
for B in [1, 4, 8, 16]:
    x = torch.randn(B, 3, 224, 224, device='cuda')
    with torch.no_grad():
        add(f"fwd B={B}", bench(lambda: model_fwd(x), 10 if B >= 16 else 30))

# Training
print("--- Training ---", file=sys.stderr)
model = DenseNet121().cuda().train()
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
    json.dump({"model": "DenseNet-121", "framework": "PyTorch", "results": results}, f, indent=2)
print("\nWrote results_py_eager.json", file=sys.stderr)
