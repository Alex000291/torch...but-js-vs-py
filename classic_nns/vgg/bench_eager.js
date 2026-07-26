/**
 * VGG-11 Benchmark (JsTorch)
 * Architecture: 8 conv layers (64->128->256->256->512->512->512->512) with MaxPool + 3 FC layers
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

// Build VGG-11
class VGG11 extends nn.Module {
    constructor() {
        super();
        // Block 1: Conv(3,64) + Pool
        this._modules.conv1 = new nn.Conv2d(3, 64, 3, { padding: 1 });
        this._modules.pool1 = new nn.MaxPool2d(2, 2);
        // Block 2: Conv(64,128) + Pool
        this._modules.conv2 = new nn.Conv2d(64, 128, 3, { padding: 1 });
        this._modules.pool2 = new nn.MaxPool2d(2, 2);
        // Block 3: Conv(128,256) + Conv(256,256) + Pool
        this._modules.conv3 = new nn.Conv2d(128, 256, 3, { padding: 1 });
        this._modules.conv4 = new nn.Conv2d(256, 256, 3, { padding: 1 });
        this._modules.pool3 = new nn.MaxPool2d(2, 2);
        // Block 4: Conv(256,512) + Conv(512,512) + Pool
        this._modules.conv5 = new nn.Conv2d(256, 512, 3, { padding: 1 });
        this._modules.conv6 = new nn.Conv2d(512, 512, 3, { padding: 1 });
        this._modules.pool4 = new nn.MaxPool2d(2, 2);
        // Block 5: Conv(512,512) + Conv(512,512) + Pool
        this._modules.conv7 = new nn.Conv2d(512, 512, 3, { padding: 1 });
        this._modules.conv8 = new nn.Conv2d(512, 512, 3, { padding: 1 });
        this._modules.pool5 = new nn.MaxPool2d(2, 2);
        // Classifier
        this._modules.fc1 = new nn.Linear(512 * 7 * 7, 4096);
        this._modules.fc2 = new nn.Linear(4096, 4096);
        this._modules.fc3 = new nn.Linear(4096, 1000);
    }
    forward(x) {
        x = this._modules.pool1.forward(this._modules.conv1.forward(x).relu());
        x = this._modules.pool2.forward(this._modules.conv2.forward(x).relu());
        x = this._modules.conv3.forward(x).relu();
        x = this._modules.pool3.forward(this._modules.conv4.forward(x).relu());
        x = this._modules.conv5.forward(x).relu();
        x = this._modules.pool4.forward(this._modules.conv6.forward(x).relu());
        x = this._modules.conv7.forward(x).relu();
        x = this._modules.pool5.forward(this._modules.conv8.forward(x).relu());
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
    console.error('=== VGG-11 (JsTorch) ===\n');

    // Forward only — use plain Tensor (not GradTensor) so intermediate activations
    // are NOT kept alive by computation graph refs. Memory = O(1) not O(iters).
    console.error('--- Forward ---');
    const model_fwd = new VGG11();
    model_fwd.eval();
    for (const B of [1, 4, 8, 16, 32]) {
        Tensor.clearCache();
        const x = Tensor.randn([B, 3, 224, 224]);
        const iters = B >= 16 ? 5 : B >= 8 ? 10 : 20;
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), iters));
    }

    // Training step (forward + backward + Adam)
    // VGG stores ALL activations for backward: memory is O(B × iters).
    // Keep iters tiny and only test small batch sizes to avoid OOM.
    console.error('--- Training ---');
    const model = new VGG11();
    model._init_grad();
    const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

    for (const B of [1, 4, 8]) {
        Tensor.clearCache();
        const x = GradTensor.randn([B, 3, 224, 224]);
        const target = GradTensor.randn([B, 1000]);
        try {
            add(`train B=${B}`, await bench(() => {
                opt.zero_grad();
                const out = model.forward(x);
                out.sub(target).pow(2).mean(1).sum().backward();
                opt.step();
            }, 5));
        } catch (e) {
            console.error(`  train B=${B}: FAILED (${e.message})`);
            add(`train B=${B}`, -1);
        }
        Tensor.clearCache();
        for (let i = 0; i < 8; i++) await yieldGC();
    }

    writeFileSync('results_js_eager.json', JSON.stringify({ model: 'VGG-11', framework: 'JsTorch', results }, null, 2));
    console.error('\nWrote results_js_eager.json');
}

main().catch(e => { console.error(e); process.exit(1); });
