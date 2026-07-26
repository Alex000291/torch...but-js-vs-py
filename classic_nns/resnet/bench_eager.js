/**
 * ResNet-18 Benchmark (JsTorch)
 * Standard ResNet-18 with BasicBlock (conv-bn-relu-conv-bn + skip connection)
 * Input: [B, 3, 224, 224], Output: 1000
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

// BasicBlock: conv-bn-relu-conv-bn + skip connection
class BasicBlock extends nn.Module {
    constructor(in_ch, out_ch, stride = 1) {
        super();
        this._modules.conv1 = new nn.Conv2d(in_ch, out_ch, 3, { stride: stride, padding: 1 });
        this._modules.bn1 = new nn.BatchNorm2d(out_ch);
        this._modules.conv2 = new nn.Conv2d(out_ch, out_ch, 3, { stride: 1, padding: 1 });
        this._modules.bn2 = new nn.BatchNorm2d(out_ch);

        // Downsample for skip connection if channel or spatial dims change
        this.has_downsample = (stride !== 1 || in_ch !== out_ch);
        if (this.has_downsample) {
            this._modules.downsample_conv = new nn.Conv2d(in_ch, out_ch, 1, { stride: stride });
            this._modules.downsample_bn = new nn.BatchNorm2d(out_ch);
        }
    }

    forward(x) {
        let identity = x;
        if (this.has_downsample) {
            identity = this._modules.downsample_bn.forward(this._modules.downsample_conv.forward(x));
        }
        let out = this._modules.conv1.forward(x);
        out = this._modules.bn1.forward(out);
        out = out.relu();
        out = this._modules.conv2.forward(out);
        out = this._modules.bn2.forward(out);
        out = out.add(identity);
        return out.relu();
    }
}

class ResNet18 extends nn.Module {
    constructor() {
        super();
        // Stem
        this._modules.conv1 = new nn.Conv2d(3, 64, 7, { stride: 2, padding: 3 });
        this._modules.bn1 = new nn.BatchNorm2d(64);
        this._modules.pool1 = new nn.MaxPool2d(3, 2, 1);

        // Layer 1: 2 x BasicBlock(64, 64, stride=1)  -> 56x56
        this._modules.layer1_0 = new BasicBlock(64, 64, 1);
        this._modules.layer1_1 = new BasicBlock(64, 64, 1);

        // Layer 2: 2 x BasicBlock(64, 128, stride=2) -> 28x28
        this._modules.layer2_0 = new BasicBlock(64, 128, 2);
        this._modules.layer2_1 = new BasicBlock(128, 128, 1);

        // Layer 3: 2 x BasicBlock(128, 256, stride=2) -> 14x14
        this._modules.layer3_0 = new BasicBlock(128, 256, 2);
        this._modules.layer3_1 = new BasicBlock(256, 256, 1);

        // Layer 4: 2 x BasicBlock(256, 512, stride=2) -> 7x7
        this._modules.layer4_0 = new BasicBlock(256, 512, 2);
        this._modules.layer4_1 = new BasicBlock(512, 512, 1);

        // FC
        this._modules.fc = new nn.Linear(512, 1000);
    }

    forward(x) {
        x = this._modules.bn1.forward(this._modules.conv1.forward(x)).relu();
        x = this._modules.pool1.forward(x);

        x = this._modules.layer1_0.forward(x);
        x = this._modules.layer1_1.forward(x);
        x = this._modules.layer2_0.forward(x);
        x = this._modules.layer2_1.forward(x);
        x = this._modules.layer3_0.forward(x);
        x = this._modules.layer3_1.forward(x);
        x = this._modules.layer4_0.forward(x);
        x = this._modules.layer4_1.forward(x);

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
    console.error('=== ResNet-18 (JsTorch) ===\n');

    // Forward only
    console.error('--- Forward ---');
    const model_fwd = new ResNet18();
    model_fwd.eval();
    for (const B of [1, 4, 8, 16]) {
        Tensor.clearCache();
        const x = new GradTensor(Tensor.randn([B, 3, 224, 224]), false);
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), B >= 16 ? 10 : 30));
    }

    // Training step (forward + backward + Adam)
    console.error('--- Training ---');
    const model = new ResNet18();
    model._init_grad();
    const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

    for (const B of [1, 4, 8, 16]) {
        Tensor.clearCache();
        const x = GradTensor.randn([B, 3, 224, 224]);
        const target = GradTensor.randn([B, 1000]);
        const trainIters = B >= 16 ? 3 : (B >= 8 ? 5 : 10);
        add(`train B=${B}`, await bench(() => {
            opt.zero_grad();
            const out = model.forward(x);
            out.sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, trainIters));
    }

    writeFileSync('results_js_eager.json', JSON.stringify({ model: 'ResNet-18', framework: 'JsTorch', results }, null, 2));
    console.error('\nWrote results_js_eager.json');
}

main().catch(e => { console.error(e); process.exit(1); });
