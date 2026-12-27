"""Independent dense checks for shared output axes and contraction fallbacks."""
from itertools import product
import unittest

import numpy as np

from bn_decomp.factor import Factor, _split_product, blocks


def dense(factors, query):
    # Broadcast over the full assignment space by indexing each original
    # factor directly. This does not use align(), eliminate() or multiply().
    hidden = sorted(set().union(*(f.axes for f in factors)) - set(query))
    grids = np.ogrid[(slice(0, 2),) * len(query)]
    index = dict(zip(query, grids))
    total = np.zeros((2,) * len(query))
    for values in product((0, 1), repeat=len(hidden)):
        index.update(zip(hidden, values))
        part = np.ones_like(total)
        for f in factors:
            part *= f.values[tuple(index[v] for v in f.axes)]
        total += part
    return total


class BlockingTests(unittest.TestCase):
    def check_joint(self, factors, query, width, expected_split):
        contract = _split_product(factors, query, query[:-width], query[-width:])
        self.assertEqual(contract is not None, expected_split)
        expected = dense(factors, query)
        actual = list(blocks(factors, query, width))
        self.assertEqual(len(actual), 2 ** max(len(query) - width, 0))
        for block in actual:
            self.assertEqual(block.shape, (2,) * min(width, len(query)))
        np.testing.assert_allclose(np.stack(actual).reshape(expected.shape),
                                   expected, rtol=2e-13, atol=1e-18)

    def test_prefix_hub_and_retained_tail_hub(self):
        rng = np.random.default_rng(809)
        tail = tuple("lkdhabcegfij")
        factors = [Factor(("x", v, "y"), rng.random((2, 2, 2))) for v in tail]
        factors.append(Factor(("x",), np.array([0., .7])))
        factors.append(Factor((), np.asarray(.3)))
        # Both fixed axes connect all components before conditioning.
        self.check_joint(factors, ("x", "y") + tail, 12, True)
        # Keep y in the output, including when it is not an endpoint axis.
        q = ("x",) + tail[:5] + ("y",) + tail[5:]
        self.check_joint(factors, q, 13, True)
        # Retained batch axis y and two summed hidden axes coincide.
        extra = [Factor((v, "y", "z", "s"), rng.random((2,) * 4))
                 for v in tail[::3]]
        self.check_joint(factors + extra, q, 13, True)

    def test_dense_component_is_not_a_star(self):
        rng = np.random.default_rng(231)
        q = tuple("adcbeifjlghk")
        # Removing a hub cannot separate the other axes of a single factor.
        f = Factor(q[::-1], rng.random((2,) * len(q)))
        self.check_joint([f], q, 12, False)

    def test_hidden_limit_and_broadcast_axes(self):
        rng = np.random.default_rng(90)
        query = tuple("ckbjhaldgife")
        factors = [Factor((v, "w"), rng.random((2, 2))) for v in query[:8]]
        self.check_joint(factors, query, 19, True)
        factors.append(Factor(("z", "w", "x", "y"), rng.random((2,) * 4)))
        self.check_joint(factors, query, 12, False)
        self.check_joint(factors, query, 9, False)
