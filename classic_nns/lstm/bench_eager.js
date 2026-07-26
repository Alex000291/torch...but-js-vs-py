/**
 * LSTM Benchmark (JsTorch eager)
 * Config: input_size=128, hidden_size=256, seq_len=32, output_size=10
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

const input_size = 128, hidden_size = 256, seq_len = 32, output_size = 10;

class LSTMModel extends nn.Module {
    constructor() {
        super();
        this._modules.rnn = new nn.LSTM(input_size, hidden_size, { batch_first: true });
        this._modules.fc = new nn.Linear(hidden_size, output_size);
    }
    forward(x) {
        const out = this._modules.rnn.forward(x);
        // LSTM returns [y, h_n, c_n]; h_n: [num_layers, B, hidden]
        const h_n = Array.isArray(out[1]) ? out[1][0] : out[1];
        const h_flat = h_n.reshape([-1, hidden_size]);
        return this._modules.fc.forward(h_flat);
    }
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

async function main() {
    console.error('=== LSTM (JsTorch eager) ===\n');

    // Forward only
    console.error('--- Forward ---');
    const model_fwd = new LSTMModel();
    model_fwd.eval();
    for (const B of [1, 8, 32, 64]) {
        const x = new GradTensor(Tensor.randn([B, seq_len, input_size]), false);
        const iters = B >= 64 ? 5 : (B >= 32 ? 10 : 20);
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(x), iters));
    }

    // Training step (forward + backward + Adam)
    console.error('--- Training ---');
    const model = new LSTMModel();
    model._init_grad();
    const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

    for (const B of [1, 8, 32, 64]) {
        const x = GradTensor.randn([B, seq_len, input_size]);
        const target = GradTensor.randn([B, output_size]);
        const iters = B >= 64 ? 5 : (B >= 32 ? 10 : 20);
        add(`train B=${B}`, await bench(() => {
            opt.zero_grad();
            const out = model.forward(x);
            out.sub(target).pow(2).mean(1).sum().backward();
            opt.step();
        }, iters));
    }

    writeFileSync('results_js_eager.json', JSON.stringify({ model: 'LSTM', framework: 'JsTorch', results }, null, 2));
    console.error('\nWrote results_js_eager.json');
}

main().catch(e => { console.error(e); process.exit(1); });
