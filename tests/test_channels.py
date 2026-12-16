from blst.channels import CHANNELS, VARIANTS, channels


def test_channel_counts():
    assert len({c.name for c in CHANNELS}) == 22
    counts = {v: len(channels(v)) for v in VARIANTS}
    assert counts == {
        "l1": 10,
        "l2": 16,
        "l3": 18,
        "l4": 22,
        "l4_no_structure": 16,
        "l4_no_shadow": 20,
    }
    assert channels("l4") == [c.name for c in CHANNELS]
