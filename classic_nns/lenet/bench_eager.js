/**
 * LeNet-5 Benchmark (JsTorch)
 * Architecture: Conv(1,6,5) -> MaxPool(2) -> Conv(6,16,5) -> MaxPool(2) -> FC(400,120) -> FC(120,84) -> FC(84,10)
 * Input: [B, 1, 28, 28] (MNIST-sized)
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

// Build LeNet
class LeNet extends nn.Module {
    constructor() {
        super();
        this._modules.conv1 = new nn.Conv2d(1, 6, 5, { padding: 2 });
        this._modules.pool1 = new nn.MaxPool2d(2, 2);
        this._modules.conv2 = new nn.Conv2d(6, 16, 5);
        this._modules.pool2 = new nn.MaxPool2d(2, 2);
        this._modules.fc1 = new nn.Linear(16 * 5 * 5, 120);
        this._modules.fc2 = new nn.Linear(120, 84);
        this._modules.fc3 = new nn.Linear(84, 10);
    }
    forward(x) {
        x = this._modules.pool1.forward(this._modules.conv1.forward(x).relu());
        x = this._modules.pool2.forward(this._modules.conv2.forward(x).relu());
        x = x.reshape([x.shape[0], -1]);
        x = this._modules.fc1.forward(x).relu();
        x = this._modules.fc2.forward(x).relu();
        return this._modules.fc3.forward(x);
    }
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

async function main() {
console.error('=== LeNet-5 (JsTorch) ===\n');

// Forward only — Tensor input: no computation graph, O(1) memory per iter
console.error('--- Forward ---');
const model_fwd = new LeNet();
model_fwd.eval();
for (const B of [1, 8, 32, 64, 128]) {
    Tensor.clearCache();
    const x = Tensor.randn([B, 1, 28, 28]);
    add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), B >= 128 ? 10 : 30));
}

// Training step (forward + backward + Adam)
console.error('--- Training ---');
const model = new LeNet();
model._init_grad();
const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

for (const B of [1, 8, 32, 64, 128]) {
    Tensor.clearCache();
    const x = GradTensor.randn([B, 1, 28, 28]);
    const target = GradTensor.randn([B, 10]);
    try {
        add(`train B=${B}`, await bench(() => {
            opt.zero_grad();
            const out = model.forward(x);
            out.sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, B >= 128 ? 5 : 15));
    } catch (e) {
        console.error(`  train B=${B}: FAILED (${e.message})`);
        add(`train B=${B}`, -1);
    }
    Tensor.clearCache();
    for (let i = 0; i < 8; i++) await yieldGC();
}

writeFileSync('results_js_eager.json', JSON.stringify({ model: 'LeNet-5', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_eager.json');

} // main
main().catch(e => { console.error(e); process.exit(1); });
