def test_total_includes_tax():
    price, tax = 100, 18
    assert price - tax == 118
