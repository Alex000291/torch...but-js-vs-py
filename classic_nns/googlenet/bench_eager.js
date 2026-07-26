/**
 * GoogLeNet (Inception v1) Benchmark (JsTorch)
 * Simplified Inception blocks with 4 branches: 1x1, 3x3 (1x1 reduce), 5x5 (1x1 reduce), maxpool+1x1
 * Input: [B, 3, 224, 224], Output: 1000
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim, cat } from '../../jstorch.js';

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

// Inception block: 4 branches concatenated along channel dim
class InceptionBlock extends nn.Module {
    constructor(in_ch, out_1x1, out_3x3_reduce, out_3x3, out_5x5_reduce, out_5x5, out_pool) {
        super();
        // Branch 1: 1x1 conv
        this._modules.b1 = new nn.Conv2d(in_ch, out_1x1, 1);

        // Branch 2: 1x1 reduce -> 3x3
        this._modules.b2_reduce = new nn.Conv2d(in_ch, out_3x3_reduce, 1);
        this._modules.b2 = new nn.Conv2d(out_3x3_reduce, out_3x3, 3, { padding: 1 });

        // Branch 3: 1x1 reduce -> 5x5
        this._modules.b3_reduce = new nn.Conv2d(in_ch, out_5x5_reduce, 1);
        this._modules.b3 = new nn.Conv2d(out_5x5_reduce, out_5x5, 5, { padding: 2 });

        // Branch 4: maxpool -> 1x1
        this._modules.b4_pool = new nn.MaxPool2d(3, 1, 1);
        this._modules.b4 = new nn.Conv2d(in_ch, out_pool, 1);
    }

    forward(x) {
        const b1 = this._modules.b1.forward(x);
        const b2 = this._modules.b2.forward(this._modules.b2_reduce.forward(x).relu());
        const b3 = this._modules.b3.forward(this._modules.b3_reduce.forward(x).relu());
        const b4 = this._modules.b4.forward(this._modules.b4_pool.forward(x));
        return cat([b1, b2, b3, b4], 1);
    }
}

class GoogLeNet extends nn.Module {
    constructor() {
        super();
        // Stem
        this._modules.conv1 = new nn.Conv2d(3, 64, 7, { stride: 2, padding: 3 });
        this._modules.pool1 = new nn.MaxPool2d(3, 2, 1);
        this._modules.conv2 = new nn.Conv2d(64, 192, 3, { padding: 1 });
        this._modules.pool2 = new nn.MaxPool2d(3, 2, 1);

        // Inception 3a: 192 -> 256
        this._modules.inc3a = new InceptionBlock(192, 64, 96, 128, 16, 32, 32);
        // Inception 3b: 256 -> 480
        this._modules.inc3b = new InceptionBlock(256, 128, 128, 192, 32, 96, 64);
        this._modules.pool3 = new nn.MaxPool2d(3, 2, 1);

        // Inception 4a: 480 -> 512
        this._modules.inc4a = new InceptionBlock(480, 192, 96, 208, 16, 48, 64);
        // Inception 4b: 512 -> 512
        this._modules.inc4b = new InceptionBlock(512, 160, 112, 224, 24, 64, 64);
        // Inception 4c: 512 -> 512
        this._modules.inc4c = new InceptionBlock(512, 128, 128, 256, 24, 64, 64);
        // Inception 4d: 512 -> 528
        this._modules.inc4d = new InceptionBlock(512, 112, 144, 288, 32, 64, 64);
        // Inception 4e: 528 -> 832
        this._modules.inc4e = new InceptionBlock(528, 256, 160, 320, 32, 128, 128);
        this._modules.pool4 = new nn.MaxPool2d(3, 2, 1);

        // Inception 5a: 832 -> 832
        this._modules.inc5a = new InceptionBlock(832, 256, 160, 320, 32, 128, 128);
        // Inception 5b: 832 -> 1024
        this._modules.inc5b = new InceptionBlock(832, 384, 192, 384, 48, 128, 128);

        // Global avg pool -> FC
        this._modules.fc = new nn.Linear(1024, 1000);
    }

    forward(x) {
        x = this._modules.pool1.forward(this._modules.conv1.forward(x).relu());
        x = this._modules.pool2.forward(this._modules.conv2.forward(x).relu());
        x = this._modules.inc3a.forward(x);
        x = this._modules.inc3b.forward(x);
        x = this._modules.pool3.forward(x);
        x = this._modules.inc4a.forward(x);
        x = this._modules.inc4b.forward(x);
        x = this._modules.inc4c.forward(x);
        x = this._modules.inc4d.forward(x);
        x = this._modules.inc4e.forward(x);
        x = this._modules.pool4.forward(x);
        x = this._modules.inc5a.forward(x);
        x = this._modules.inc5b.forward(x);
        // Global average pooling: [B, C, H, W] -> [B, C]
        x = x.mean(3, true).mean(2, true);
        x = x.reshape([x.shape[0], -1]);
        return this._modules.fc.forward(x);
    }
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

async function main() {
console.error('=== GoogLeNet (JsTorch) ===\n');

// Forward only — Tensor input: no computation graph, O(1) memory per iter
console.error('--- Forward ---');
const model_fwd = new GoogLeNet();
model_fwd.eval();
for (const B of [1, 4, 8, 16]) {
    Tensor.clearCache();
    const x = Tensor.randn([B, 3, 224, 224]);
    const iters = B >= 16 ? 5 : B >= 8 ? 10 : 20;
    try {
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), iters));
    } catch (e) {
        console.error(`  fwd B=${B}: FAILED (${e.message})`);
        add(`fwd B=${B}`, -1);
    }
    Tensor.clearCache();
    for (let i = 0; i < 8; i++) await yieldGC();
}

// Training step (forward + backward + Adam)
// Note: GoogLeNet uses cat() which requires GradTensor.cat dispatch — may crash.
console.error('--- Training ---');
const model = new GoogLeNet();
model._init_grad();
const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

for (const B of [1, 4, 8, 16]) {
    Tensor.clearCache();
    const x = GradTensor.randn([B, 3, 224, 224]);
    const target = GradTensor.randn([B, 1000]);
    const iters = B >= 16 ? 3 : B >= 8 ? 5 : 10;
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

writeFileSync('results_js_eager.json', JSON.stringify({ model: 'GoogLeNet', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_eager.json');

} // main
main().catch(e => { console.error(e); process.exit(1); });
