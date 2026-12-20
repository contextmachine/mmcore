import numpy as np

RATIONAL = True

_P1 = np.array([[[26.44006464, -11.11732309, 46.51978915], [26.44006464, -24.15357802, 0.]],
                [[26.44006464, -11.11732309, 46.51978915], [13.40380971, -24.15357802, 0.]],
                [[26.44006464, -11.11732309, 46.51978915], [13.40380971, -11.11732309, 0.]]])
_W1 = np.array([[1., 1.], [0.70710678, 0.70710678], [1., 1.]])

_P2 = np.array([[[21.61898362, -23.22934688, 0.], [28.29755124, -12.03378182, 46.51978915]],
                [[21.61898362, -23.22934688, 0.], [17.10198618, -5.3552142, 46.51978915]],
                [[21.61898362, -23.22934688, 0.], [10.42341856, -16.55077926, 46.51978915]]])
_W2 = np.array([[1., 1.], [0.70710678, 0.70710678], [1., 1.]])

S1 = np.concatenate([_P1 * _W1[..., None], _W1[..., None]], axis=-1)
S2 = np.concatenate([_P2 * _W2[..., None], _W2[..., None]], axis=-1)


if __name__ == "__main__":
    from mmcore.numeric.intersection.ssx._bez_ssx5 import bez_ssx
    from time import perf_counter

    for tol in (1e-3, 1e-5):
        start = perf_counter()
        result = bez_ssx(S1, S2, tol, rational=True)
        elapsed = perf_counter() - start
        print(f"atol={tol} time={elapsed:.4f}s complete={result['complete']} "
              f"reasons={result['status']['reasons']} points={len(result['points'])} "
              f"csx={result['status']['work']['csx_calls']}")
        for branch in result['branches']:
            xyz = branch.curve[1]
            length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
            print(f"{branch.kind} closed={branch.closed} length={length:.8f} vertices={len(xyz)}")
