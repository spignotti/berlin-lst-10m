from blst.channels import CHANNELS, VARIANTS, channels


def test_channel_counts():
    assert len({c.name for c in CHANNELS}) == 23
    counts = {v: len(channels(v)) for v in VARIANTS}
    assert counts == {
        "l1": 10,
        "l2": 16,
        "l3": 18,
        "l4": 23,
        "l4_no_structure": 17,
        "l4_no_shadow": 21,
    }
    assert channels("l4") == [c.name for c in CHANNELS]
