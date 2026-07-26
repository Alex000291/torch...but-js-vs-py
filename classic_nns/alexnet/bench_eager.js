/**
 * AlexNet Benchmark (JsTorch)
 * Architecture: 5 conv layers (with MaxPool) + 3 FC layers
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

// Build AlexNet
class AlexNet extends nn.Module {
    constructor() {
        super();
        this._modules.conv1 = new nn.Conv2d(3, 64, 11, { stride: 4, padding: 2 });
        this._modules.pool1 = new nn.MaxPool2d(3, 2);
        this._modules.conv2 = new nn.Conv2d(64, 192, 5, { padding: 2 });
        this._modules.pool2 = new nn.MaxPool2d(3, 2);
        this._modules.conv3 = new nn.Conv2d(192, 384, 3, { padding: 1 });
        this._modules.conv4 = new nn.Conv2d(384, 256, 3, { padding: 1 });
        this._modules.conv5 = new nn.Conv2d(256, 256, 3, { padding: 1 });
        this._modules.pool3 = new nn.MaxPool2d(3, 2);
        this._modules.fc1 = new nn.Linear(256 * 6 * 6, 4096);
        this._modules.fc2 = new nn.Linear(4096, 4096);
        this._modules.fc3 = new nn.Linear(4096, 1000);
    }
    forward(x) {
        x = this._modules.pool1.forward(this._modules.conv1.forward(x).relu());
        x = this._modules.pool2.forward(this._modules.conv2.forward(x).relu());
        x = this._modules.conv3.forward(x).relu();
        x = this._modules.conv4.forward(x).relu();
        x = this._modules.pool3.forward(this._modules.conv5.forward(x).relu());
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
console.error('=== AlexNet (JsTorch) ===\n');

// Forward only — plain Tensor (no graph, O(1) memory per iter)
console.error('--- Forward ---');
const model_fwd = new AlexNet();
model_fwd.eval();
for (const B of [1, 4, 8, 16, 32]) {
    Tensor.clearCache();
    const x = Tensor.randn([B, 3, 224, 224]);
    const iters = B >= 16 ? 5 : B >= 8 ? 10 : 20;
    add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), iters));
}

// Training step (forward + backward + Adam)
console.error('--- Training ---');
const model = new AlexNet();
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

writeFileSync('results_js_eager.json', JSON.stringify({ model: 'AlexNet', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_eager.json');

} // main
main().catch(e => { console.error(e); process.exit(1); });
