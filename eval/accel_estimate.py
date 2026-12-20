"""What would a stronger model cost per sentence? Counts the multiply-adds of every part analytically and, given
the times `python -m hush.accel_bench` measured on the Mac, projects them onto bigger models.

    .venv/bin/python eval/accel_estimate.py                         # the work per sentence (machine-independent)
    .venv/bin/python eval/accel_estimate.py --enc-s 0.06 --read-s 1.4 [--frontend-share 0.64]
        --enc-s    measured seconds for ONE current encoder with the engine that won (per 2.6 s clip)
        --read-s   measured "reading" seconds of the app (two models + language model, beam 20)

Projection rule: seeing scales with encoder multiply-adds on the same engine; reading scales with decoder
multiply-adds per hypothesis-step (same beam, cached cross-attention), times the longer token sequences of
USR's 1000-unit vocabulary. Both are first-order: big layers use the hardware better than small ones, so the
bench's direct timing of USR-sized encoders ("Bigger models" section) overrides this where available.
"""
import argparse

T = 65          # frames (2.6 s)
TOK5000 = 14    # decoding steps per sentence with the 5000-unit vocabulary (about 10 words)
TOK1000 = 20    # ... with USR's 1000-unit vocabulary (measured ratio on LRS3 labels is about 1.4)
BEAM = 20


def resnet_frontend():
    """Conv3d(1,64,(5,7,7),s2) + max-pool + ResNet-18 trunk on 88x88 crops: multiply-adds per frame."""
    m = 44 * 44 * 64 * 5 * 7 * 7
    for hw, cin, cout in ((22, 64, 64), (11, 64, 128), (6, 128, 256), (3, 256, 512)):
        px = hw * hw
        m += px * cout * cin * 9 + 3 * px * cout * cout * 9 + (px * cout * cin if cin != cout else 0)
    return m


def enc_layer(d, ff, conformer):
    """Per frame: attention projections (q, k, v, out; positions for 2T-1 offsets), score/value products, feed-forward."""
    m = 4 * d * d + 2 * d * d + 4 * T * d + 2 * d * ff
    if conformer:  # macaron feed-forward + convolution module (pointwise 2d, depthwise k=31, pointwise)
        m += 2 * d * ff + 2 * d * d + 31 * d + d * d
    return m


def dec_step(d, ff, layers, vocab):
    """One hypothesis, one step, cached self-attention states and cross-attention keys/values (hush/fast.py)."""
    return layers * (4 * d * d + 2 * d * d + 2 * d * ff) + d * vocab


MODELS = {  # name: (encoder d, ff, layers, conformer, decoder layers, vocab, params M, published LRS3 WER %)
    'Auto-AVSR (current, each of 2)': (768, 3072, 12, True, 6, 5049, 250, '19.1 / 20.3'),
    'USR 2.0 Base+': (768, 3072, 12, False, 6, 1049, 171, '24.8'),
    'USR 2.0 Large': (1024, 4096, 24, False, 9, 1049, 503, '21.5'),
    'USR 2.0 Huge': (1280, 5120, 32, False, 9, 1049, 953, '17.6'),
}
LM_STEP = 16 * (4 * 512 * 512 + 2 * 512 * 2048) + 512 * 5049  # the app's 16-layer language model, per hypothesis-step


def work():
    rows = {}
    f = resnet_frontend() * T
    for name, (d, ff, L, conf, dl, vocab, params, wer) in MODELS.items():
        e = f + enc_layer(d, ff, conf) * L * T
        s = dec_step(d, ff, dl, vocab)
        tok = TOK5000 if vocab > 2000 else TOK1000
        rows[name] = dict(front=f, enc=e, step=s, beam=s * BEAM * tok, rescore=s * 10 * tok, params=params, wer=wer, tok=tok)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enc-s', type=float); ap.add_argument('--read-s', type=float)
    ap.add_argument('--other-s', type=float, default=0.0, help='anything else per sentence (crop, landmarks)')
    a = ap.parse_args()
    r = work()
    G = 1e9
    print(f'Work per {T / 25:.1f} s sentence, in billions of multiply-adds (beam {BEAM}):')
    print(f'  {"model":<32}{"params":>7}{"WER":>13}{"seeing":>9}{"(front-end)":>12}{"reading, beam":>15}{"scoring 10":>12}')
    for n, v in r.items():
        print(f'  {n:<32}{v["params"]:>6}M{v["wer"]:>13}{v["enc"] / G:>9.1f}{v["front"] / G:>12.1f}{v["beam"] / G:>15.1f}{v["rescore"] / G:>12.1f}')
    cur = r['Auto-AVSR (current, each of 2)']
    lm = LM_STEP * BEAM * TOK5000
    app_see, app_read = 2 * cur['enc'], 2 * cur['beam'] + lm
    print(f'  the app today (2 models + language model): seeing {app_see / G:.1f}, reading {app_read / G:.1f} '
          f'(language model {lm / G:.1f}); CTC prefix scoring not counted')
    if a.enc_s is None or a.read_s is None:
        print('Give --enc-s and --read-s (from python -m hush.accel_bench on the Mac) for seconds.')
        return
    per_enc = a.enc_s / cur['enc']; per_read = a.read_s / app_read
    def see(n): return r[n]['enc'] * per_enc
    def read(n, lm_too=False): return (r[n]['beam'] + (lm if lm_too else 0)) * per_read
    def score(n): return r[n]['rescore'] * per_read * 0.5  # one batched pass instead of ~20 small steps: assume 2x better use of the CPU
    print(f'\nProjected seconds per sentence on this Mac (measured: one encoder {a.enc_s:.2f}s, reading {a.read_s:.2f}s, other {a.other_s:.2f}s); budget 3 s:')
    opts = [
        ('today: 2 models, beam 20', 2 * a.enc_s, a.read_s),
        ('2 models, beam 40', 2 * a.enc_s, 2 * a.read_s),
        ('3 Auto-AVSR models, beam 20', 3 * a.enc_s, (3 * cur['beam'] + lm) * per_read),
        ('today + USR Base+ scoring the 10-best', 2 * a.enc_s + see('USR 2.0 Base+'), a.read_s + score('USR 2.0 Base+')),
        ('today + USR Large scoring the 10-best', 2 * a.enc_s + see('USR 2.0 Large'), a.read_s + score('USR 2.0 Large')),
        ('today + USR Huge scoring the 10-best', 2 * a.enc_s + see('USR 2.0 Huge'), a.read_s + score('USR 2.0 Huge')),
        ('USR Huge alone, beam 20, no language model', see('USR 2.0 Huge'), read('USR 2.0 Huge')),
        ('USR Huge alone, beam 10', see('USR 2.0 Huge'), read('USR 2.0 Huge') / 2),
        ('USR Huge + main model voting, beam 20', a.enc_s + see('USR 2.0 Huge'), read('USR 2.0 Huge') + (cur['beam'] + lm) * per_read),
    ]
    for name, s, rd in opts:
        tot = s + rd + a.other_s
        print(f'  {name:<44} seeing {s:5.2f}  reading {rd:5.2f}  total {tot:5.2f}  {"fits" if tot <= 3 else "too slow"}')


if __name__ == '__main__':
    main()
