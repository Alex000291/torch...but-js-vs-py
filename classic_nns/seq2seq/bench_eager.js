/**
 * Seq2Seq Benchmark (JsTorch)
 * Architecture: Encoder-Decoder with GRU
 *   Encoder: nn.GRU(input_size, hidden_size)
 *   Decoder: nn.GRU(input_size, hidden_size) + nn.Linear(hidden_size, vocab_size)
 * Input: [B, enc_seq, input_size], Output: [B, dec_seq, vocab_size]
 * Config: input_size=64, hidden_size=128, enc_seq=20, dec_seq=20, vocab_size=100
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

class Encoder extends nn.Module {
    constructor(input_size, hidden_size) {
        super();
        this._modules.gru = new nn.GRU(input_size, hidden_size, {
            num_layers: 1, bidirectional: false, batch_first: true
        });
    }

    forward(x) {
        // x: [B, enc_seq, input_size]
        // Returns [output, h_n] where h_n is [num_layers, B, hidden]
        const [, h_n] = this._modules.gru.forward(x);
        return h_n; // [1, B, hidden]
    }
}

class Decoder extends nn.Module {
    constructor(input_size, hidden_size, vocab_size) {
        super();
        this._modules.gru = new nn.GRU(input_size, hidden_size, {
            num_layers: 1, bidirectional: false, batch_first: true
        });
        this._modules.fc = new nn.Linear(hidden_size, vocab_size);
    }

    forward(x, h0) {
        // x: [B, dec_seq, input_size]
        // h0: [1, B, hidden]
        const [output, h_n] = this._modules.gru.forward(x, h0);
        // output: [B, dec_seq, hidden] -> reshape to [B*dec_seq, hidden] for linear
        const B = output.shape[0];
        const dec_seq = output.shape[1];
        const hidden_size = output.shape[2];
        const flat = output.reshape([B * dec_seq, hidden_size]);
        const logits = this._modules.fc.forward(flat);
        return logits.reshape([B, dec_seq, -1]);
    }
}

class Seq2Seq extends nn.Module {
    constructor(input_size, hidden_size, vocab_size) {
        super();
        this._modules.encoder = new Encoder(input_size, hidden_size);
        this._modules.decoder = new Decoder(input_size, hidden_size, vocab_size);
    }

    forward(src, tgt) {
        // src: [B, enc_seq, input_size]
        // tgt: [B, dec_seq, input_size]
        const h_n = this._modules.encoder.forward(src); // [1, B, hidden]
        return this._modules.decoder.forward(tgt, h_n); // [B, dec_seq, vocab_size]
    }
}

const results = [];
function add(label, us) {
    results.push({ label, us: +us.toFixed(1) });
    console.error(`  ${label}: ${us.toFixed(1)} us`);
}

async function main() {
console.error('=== Seq2Seq (JsTorch) ===\n');

const input_size = 64, hidden_size = 128, enc_seq = 20, dec_seq = 20, vocab_size = 100;

// Forward only — Tensor inputs: no computation graph
console.error('--- Forward ---');
const model_fwd = new Seq2Seq(input_size, hidden_size, vocab_size);
model_fwd.eval();
for (const B of [1, 8, 32]) {
    const src = Tensor.randn([B, enc_seq, input_size]);
    const tgt = Tensor.randn([B, dec_seq, input_size]);
    try {
        add(`fwd B=${B}`, await bench(() => model_fwd.forward(src, tgt), B >= 32 ? 10 : 20));
    } catch (e) {
        console.error(`  fwd B=${B}: FAILED (${e.message})`);
        add(`fwd B=${B}`, -1);
    }
}

// Training step (forward + backward + Adam)
console.error('--- Training ---');
const model = new Seq2Seq(input_size, hidden_size, vocab_size);
model._init_grad();
const opt = new optim.Adam(model.parameters(), { lr: 0.001 });

for (const B of [1, 8, 32]) {
    const src = GradTensor.randn([B, enc_seq, input_size]);
    const tgt = GradTensor.randn([B, dec_seq, input_size]);
    const target = GradTensor.randn([B, dec_seq, vocab_size]);
    const iters = B >= 32 ? 5 : 10;
    try {
        add(`train B=${B}`, await bench(() => {
            opt.zero_grad();
            const out = model.forward(src, tgt);
            out.sub(target).pow(2).mean(2).sum().backward();
            opt.step();
        }, iters));
    } catch (e) {
        console.error(`  train B=${B}: FAILED (${e.message})`);
        add(`train B=${B}`, -1);
    }
}

writeFileSync('results_js_eager.json', JSON.stringify({ model: 'Seq2Seq', framework: 'JsTorch', results }, null, 2));
console.error('\nWrote results_js_eager.json');

} // main
main().catch(e => { console.error(e); process.exit(1); });
