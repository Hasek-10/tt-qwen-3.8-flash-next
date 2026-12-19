"""Predicted us a step for M rows: the measured one-row segments plus terms that grow with the rows (NOTES.md 8k)."""
U = {1: 10.0, 2: 17.03, 3: 23.29, 5: 34.22}  # measured mean unions, 282-306 windows on 6 layers
P90 = {1: 10, 2: 20, 3: 28, 5: 41}
def step(m, u, c, pairs):
    base = {1: 50.0, 2: 63.4}[pairs]
    w01 = 1.9 + max(1.04 * u, 200 * m * c / 1350)          # gate|up: DRAM per expert, or tiles x cycles on a streamer
    w2 = 2.5 + max(0.52 * u, 100 * m * c / 1350)           # down
    one = 1.9 + 10.4 + 2.5 + 5.2
    fixed = {1: 82, 2: 122}[pairs] * 20 * (m - 1) / 1350   # further rows on an already loaded weight tile
    kb = {1: 5.7 + 3.5 + 10.2, 2: 2 * 5.7 + 3.5 + 10.2}[pairs]
    xch = kb * (m - 1) / 8 + (0 if m == 1 else 0.7 * (pairs + 2))
    return base + (w01 + w2 - one) + fixed + xch + (0 if m == 1 else 2.0)
for pairs, today5 in ((1, 268), (2, 329)):
    for m in (1, 2, 3, 5):
        if m == 1:
            print(f'{pairs} pair(s) 1 row: {step(1, 10, 40, pairs):.1f} (measured)'); continue
        lo, hi, p90 = step(m, U[m], 40, pairs), step(m, U[m], 60, pairs), step(m, P90[m], 60, pairs)
        print(f'{pairs} pair(s) {m} rows: {lo:.0f}-{hi:.0f} us, {lo / m:.0f}-{hi / m:.0f} a row; p90 union {p90:.0f}' + (f'; today {today5}: {today5 / hi:.1f}-{today5 / lo:.1f}x' if m == 5 else ''))
