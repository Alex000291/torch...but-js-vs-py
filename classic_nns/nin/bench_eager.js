/**
 * Network in Network (NiN) Benchmark (JsTorch)
 * Architecture: 3 NiN blocks (conv + 1x1 conv + 1x1 conv) with MaxPool, then global avg pool
 * Input: [B, 3, 224, 224], Output: 1000 classes
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim } from '../../jstorch.js';

const _sync = Tensor.randn([1]);
function sync() { _sync.toArray(); }
const yieldGC = () => new Promise(r => setImmediate(r));

async function bench(fn, iters = 30) {
    for (let i = 0; i < 5; i++) { fn(); await yieldGC(); }
    sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();
    sync();
    const us = (performance.now() - t0) / iters * 1000;
    for (let i = 0; i < 8; i++) await yieldGC();
    return us;
}

// Build NiN
class NiN extends nn.Module {
    constructor() {
        super();
        // Block 1: Conv(3,96,11,s=4,p=1) + 1x1(96,96) + 1x1(96,96) + MaxPool(3,s=2)
        this._modules.conv1 = new nn.Conv2d(3, 96, 11, { stride: 4, padding: 1 });
        this._modules.mlp1_1 = new nn.Conv2d(96, 96, 1);
        this._modules.mlp1_2 = new nn.Conv2d(96, 96, 1);
        this._modules.pool1 = new nn.MaxPool2d(3, 2);
        // Block 2: Conv(96,256,5,p=2) + 1x1(256,256) + 1x1(256,256) + MaxPool(3,s=2)
        this._modules.conv2 = new nn.Conv2d(96, 256, 5, { padding: 2 });
        this._modules.mlp2_1 = new nn.Conv2d(256, 256, 1);
        this._modules.mlp2_2 = new nn.Conv2d(256, 256, 1);
        this._modules.pool2 = new nn.MaxPool2d(3, 2);
        // Block 3: Conv(256,384,3,p=1) + 1x1(384,384) + 1x1(384,1000) + MaxPool(3,s=2)
        this._modules.conv3 = new nn.Conv2d(256, 384, 3, { padding: 1 });
        this._modules.mlp3_1 = new nn.Conv2d(384, 384, 1);
        this._modules.mlp3_2 = new nn.Conv2d(384, 1000, 1);
        this._modules.pool3 = new nn.MaxPool2d(3, 2);
    }
    forward(x) {
        // Block 1
        x = this._modules.conv1.forward(x).relu();
        x = this._modules.mlp1_1.forward(x).relu();
        x = this._modules.pool1.forward(this._modules.mlp1_2.forward(x).relu());
        // Block 2
        x = this._modules.conv2.forward(x).relu();
        x = this._modules.mlp2_1.forward(x).relu();
        x = this._modules.pool2.forward(this._modules.mlp2_2.forward(x).relu());
        // Block 3
        x = this._modules.conv3.forward(x).relu();
        x = this._modules.mlp3_1.forward(x).relu();
        x = this._modules.pool3.forward(this._modules.mlp3_2.forward(x).relu());
        // Global average pooling
        x = x.mean(3, true).mean(2, true);  // [B, 1000, 1, 1]
        x = x.reshape([x.shape[0], -1]);    // [B, 1000]
        return x;
    }
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

async function main() {
console.error('=== Network in Network (JsTorch) ===\n');

// Forward only — Tensor input: no computation graph, O(1) memory per iter
console.error('--- Forward ---');
const model_fwd = new NiN();
model_fwd.eval();
for (const B of [1, 4, 8, 16, 32]) {
    Tensor.clearCache();
    const x = Tensor.randn([B, 3, 224, 224]);
    const iters = B >= 16 ? 5 : B >= 8 ? 10 : 20;
    add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), iters));
}

// Training step (forward + backward + Adam)
console.error('--- Training ---');
const model = new NiN();
model._init_grad();
const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

for (const B of [1, 4, 8, 16, 32]) {
    Tensor.clearCache();
    const x = GradTensor.randn([B, 3, 224, 224]);
    const target = GradTensor.randn([B, 1000]);
    const iters = B >= 32 ? 5 : 10;
    try {
        add(`train B=${B}`, await bench(() => {
            opt.zero_grad();
            const out = model.forward(x);
            out.sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, iters));
    } catch (e) {
        console.error(`  train B=${B}: FAILED (${e.message})`);
        add(`train B=${B}`, -1);
    }
    Tensor.clearCache();
    for (let i = 0; i < 8; i++) await yieldGC();
}

writeFileSync('results_js_eager.json', JSON.stringify({ model: 'Network in Network', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_eager.json');

} // main
main().catch(e => { console.error(e); process.exit(1); });
