from sutra_forecasting.intermittent import intermittent_rate


def test_intermittent_rates():
    history = [0, 10, 0, 20]
    assert intermittent_rate(history, "croston", alpha=0.5) == 7.5
    assert intermittent_rate(history, "sba", alpha=0.5) == 5.625
    assert intermittent_rate(history, "tsb", alpha=0.5, beta=0.5) == 9.375
    assert intermittent_rate(history + [0], "tsb", alpha=0.5, beta=0.5) == 4.6875
