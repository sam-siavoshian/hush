"""How much of the "person" in a weight change is camera and light? Same people, their clips under one made-up session."""
from r6_subspace_lib import *


def main():
    A0, A1 = f'{S}/runs/lombard_n30', f'{S}/runs/lombard_n30_session'
    ppl = sorted(os.path.basename(f)[:-6] for f in glob.glob(f'{A1}/*_h1.pt') if os.path.exists(f.replace('_h1', '_h0')))
    get = lambda d, h: torch.nn.functional.normalize(torch.stack([torch.load(f'{d}/{p}_h{h}.pt').float() for p in ppl]))
    p0, p1, s0, s1 = get(A0, 0), get(A0, 1), get(A1, 0), get(A1, 1); off = ~torch.eye(len(ppl), dtype=torch.bool)
    show = lambda t, *C: print(f'{t:<58} same person {torch.stack([c.diag() for c in C]).mean():.3f}  other person {torch.stack([c[off] for c in C]).mean():.3f}')
    print(len(ppl), 'people; cosine between runs on different clips')
    show('both as recorded', p0 @ p1.T); show('both in the made-up session', s0 @ s1.T); show('one as recorded, one in the made-up session', p0 @ s1.T, s0 @ p1.T)


if __name__ == '__main__':
    main()
