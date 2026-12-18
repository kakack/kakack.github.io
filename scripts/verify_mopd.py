"""Reproduce the fixed-prefix MOPD example. Python 3, standard library only.

Each action is one token. All teachers see the same history and have full
support. Equal weights are constants, independent of the sampled action.
"""
from math import exp, fsum, isclose, log, sqrt


def normalize(xs):
    total = fsum(xs)
    return tuple(x / total for x in xs)


def softmax(z):
    return normalize([exp(x - max(z)) for x in z])


def kl(q, p):
    return fsum(x * log(x / y) for x, y in zip(q, p))


def check(xs, ys, tol=1e-8):
    assert len(xs) == len(ys)
    for x, y in zip(xs, ys):
        assert isclose(x, y, abs_tol=tol, rel_tol=tol), (xs, ys)


def verify_teachers():
    left = (0.9599, 0.0001, 0.04)
    right = (0.0001, 0.9599, 0.04)
    avg = tuple((a + b) / 2 for a, b in zip(left, right))
    geometric = [sqrt(a * b) for a, b in zip(left, right)]
    target = normalize(geometric)
    print("Arithmetic target", avg)
    print("Reverse KL target", target)
    check(avg, (0.48, 0.48, 0.04))
    check(target, softmax([0.5 * (log(a) + log(b)) for a, b in zip(left, right)]))

    # Dropping each teacher's last-ranked item makes C the only common choice.
    kept = [g if min(a, b) >= 0.04 else 0.0
            for a, b, g in zip(left, right, geometric)]
    check(normalize(kept), (0., 0., 1.))
    print("Top-2 with missing entries set to zero", normalize(kept))

    def objective(z):
        q = softmax(z)
        return (kl(q, left) + kl(q, right)) / 2

    # Differentiate the actual objective with a central finite difference.
    # Separately average the three sampled score-function gradients exactly.
    for z in [(0., 0., 0.), (2., -1., 1.), tuple(map(log, target))]:
        q = softmax(z)
        check([objective(z)], [kl(q, target) - log(fsum(geometric))])
        reward = [0.5 * (log(a) + log(b)) - log(c)
                  for a, b, c in zip(left, right, q)]
        sampled = [-fsum(q[i] * reward[i] * ((i == j) - q[j])
                         for i in range(3)) for j in range(3)]
        eps = 1e-5

        def shift(j, d):
            return [v + (i == j) * d for i, v in enumerate(z)]

        numeric = [(objective(shift(j, eps)) - objective(shift(j, -eps))) / (2 * eps)
                   for j in range(3)]
        check(sampled, numeric)
        if z == (0., 0., 0.):
            print("Uniform start, mean log-ratio by action", reward)
            print("Gradient of loss wrt logits", numeric)
            assert max(reward) < 0 and numeric[2] < 0
    check(sampled, (0., 0., 0.))

    # Sensitivity to the second teacher's small probability, holding C fixed.
    for small in (0.0001, 0.001, 0.01):
        g = sqrt((0.96 - small) * small)
        print(f"tail={small:.2%}: P(C)={0.04 / (2*g + 0.04):.4%}")


def verify_two_steps():
    # A and B have identical first-step mass. Both teachers agree after A.
    # After B their conditional distributions are swapped.
    left = (0.25, 0.25, 0.5 * 0.99, 0.5 * 0.01)
    right = (0.25, 0.25, 0.5 * 0.01, 0.5 * 0.99)
    paths = normalize([sqrt(x * y) for x, y in zip(left, right)])
    first = (sum(paths[:2]), sum(paths[2:]))
    check([first[0]], [1 / (1 + 2 * sqrt(0.99 * 0.01))])
    print("First step, local target", (0.5, 0.5), "sequence target", first)


if __name__ == "__main__":
    verify_teachers()
    verify_two_steps()
    print("All checks passed.")
