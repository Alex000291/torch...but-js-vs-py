/**
 * DenseNet-121 (simplified) Benchmark (JsTorch)
 * Dense blocks with BN-ReLU-Conv pattern, transition layers with 1x1 conv + AvgPool2d
 * 3 dense blocks with [6, 12, 8] layers, growth_rate=16
 * Input: [B, 3, 224, 224], Output: 1000
 */
import { writeFileSync } from 'fs';
import { Tensor, GradTensor, nn, optim, cat } from '../../jstorch.js';

const _sync = Tensor.randn([1]);
function sync() { _sync.toArray(); }

// Yield to the event loop once, letting V8 minor GC collect dead wrappers.
const yieldGC = () => new Promise(r => setImmediate(r));

// bench() is async: warmup with event-loop yields (lets V8 GC run between
// warmup iterations so GPU bins_ are populated before the tight timing loop).
async function bench(fn, iters = 30) {
    for (let i = 0; i < 5; i++) {
        fn();
        await yieldGC();   // give V8 GC a chance after each warmup call
    }
    sync();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) fn();   // tight, timed loop
    sync();
    const us = (performance.now() - t0) / iters * 1000;
    // Yield several times after the timing loop so V8 GC can collect dead
    // wrappers from those iterations before the next clearCache() call.
    for (let i = 0; i < 8; i++) await yieldGC();
    return us;
}

// DenseLayer: BN-ReLU-Conv(1x1, 4*growth) -> BN-ReLU-Conv(3x3, growth)
class DenseLayer extends nn.Module {
    constructor(in_ch, growth) {
        super();
        this._modules.bn1 = new nn.BatchNorm2d(in_ch);
        this._modules.conv1 = new nn.Conv2d(in_ch, 4 * growth, 1);

        this._modules.bn2 = new nn.BatchNorm2d(4 * growth);
        this._modules.conv2 = new nn.Conv2d(4 * growth, growth, 3, { padding: 1 });
    }

    forward(x) {
        let out = this._modules.conv1.forward(this._modules.bn1.forward(x).relu());
        out = this._modules.conv2.forward(this._modules.bn2.forward(out).relu());
        return out;
    }
}

// DenseBlock: concatenate outputs of all layers
class DenseBlock extends nn.Module {
    constructor(num_layers, in_ch, growth) {
        super();
        this.num_layers = num_layers;
        let ch = in_ch;
        for (let i = 0; i < num_layers; i++) {
            this._modules[`layer${i}`] = new DenseLayer(ch, growth);
            ch += growth;
        }
    }

    forward(x) {
        const features = [x];
        for (let i = 0; i < this.num_layers; i++) {
            const new_feat = this._modules[`layer${i}`].forward(cat(features, 1));
            features.push(new_feat);
        }
        return cat(features, 1);
    }
}

// Transition: BN-ReLU-Conv(1x1, out_ch) -> AvgPool(2,2)
class Transition extends nn.Module {
    constructor(in_ch, out_ch) {
        super();
        this._modules.bn = new nn.BatchNorm2d(in_ch);
        this._modules.conv = new nn.Conv2d(in_ch, out_ch, 1);
        this._modules.pool = new nn.AvgPool2d(2, 2);
    }

    forward(x) {
        x = this._modules.conv.forward(this._modules.bn.forward(x).relu());
        return this._modules.pool.forward(x);
    }
}

class DenseNet121 extends nn.Module {
    constructor() {
        super();
        const growth = 16;
        const block_config = [6, 12, 8];
        const num_init = 64;  // initial feature maps

        // Initial stem
        this._modules.conv0 = new nn.Conv2d(3, num_init, 7, { stride: 2, padding: 3 });
        this._modules.bn0 = new nn.BatchNorm2d(num_init);
        this._modules.pool0 = new nn.MaxPool2d(3, 2, 1);

        // Dense blocks + transitions
        let num_features = num_init;
        for (let i = 0; i < block_config.length; i++) {
            this._modules[`dense${i}`] = new DenseBlock(block_config[i], num_features, growth);
            num_features += block_config[i] * growth;
            if (i !== block_config.length - 1) {
                const out_ch = Math.floor(num_features / 2);
                this._modules[`trans${i}`] = new Transition(num_features, out_ch);
                num_features = out_ch;
            }
        }

        // Final FC
        this._modules.fc = new nn.Linear(num_features, 1000);
    }

    forward(x) {
        x = this._modules.bn0.forward(this._modules.conv0.forward(x)).relu();
        x = this._modules.pool0.forward(x);

        x = this._modules.dense0.forward(x);
        x = this._modules.trans0.forward(x);
        x = this._modules.dense1.forward(x);
        x = this._modules.trans1.forward(x);
        x = this._modules.dense2.forward(x);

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
    console.error('=== DenseNet-121 (JsTorch) ===\n');

    // Forward only
    console.error('--- Forward ---');
    const model_fwd = new DenseNet121();
    model_fwd.eval();
    for (const B of [1, 4, 8, 16]) {
        Tensor.clearCache();   // free cached GPU allocs from previous batch size
        const x = new GradTensor(Tensor.randn([B, 3, 224, 224]), false);
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), B >= 16 ? 10 : 30));
    }

    // Training step (forward + backward + Adam)
    console.error('--- Training ---');
    const model = new DenseNet121();
    model._init_grad();
    const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

    for (const B of [1, 4, 8, 16]) {
        Tensor.clearCache();   // free cached GPU allocs from previous batch size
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

    writeFileSync('results_js_eager.json', JSON.stringify({ model: 'DenseNet-121', framework: 'JsTorch', results }, null, 2));
    console.error('\nWrote results_js_eager.json');
}

main().catch(e => { console.error(e); process.exit(1); });
