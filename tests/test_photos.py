"""Real-photo shots: licence filter, shortlist mixing, band size, description credits."""
from pipeline import footage
from pipeline.compose import photo_band
from pipeline.upload import photo_credits


def test_photo_licences_reuse_only():
    ok = ["CC0", "CC BY 4.0", "CC BY-SA 3.0", "Public domain", "PDM-owner"]
    bad = ["CC BY-NC 2.0", "CC BY-ND 4.0", "Copyrighted", "", "GFDL"]
    assert all(footage._FREE_LICENCE.match(x) for x in ok)
    assert not any(footage._FREE_LICENCE.match(x) for x in bad)


def test_shortlist_includes_matching_photos():
    vids = [{"id": f"v{i}", "kind": None, "relevance": 1.0} for i in range(6)]
    pics = [{"id": f"p{i}", "kind": "photo", "relevance": 0.5} for i in range(3)]
    head = footage.mix_shortlist(vids + pics)[: footage.SHORTLIST]
    assert [c["id"] for c in head] == ["v0", "v1", "p0", "p1"]
    assert footage.mix_shortlist(vids)[: footage.SHORTLIST] == vids[: footage.SHORTLIST]


def test_photo_band_fills_width_for_squarish_photos():
    assert photo_band(1920, 1080) == 1180     # wide: pans across
    assert photo_band(1200, 1200) == 1180     # square already fills 1080 at 1180 high
    assert photo_band(1000, 1250) == 1350     # taller: band grows so there are no side gaps


def test_photo_credits_once_per_photo():
    a = {"author": "MadCow311", "licence": "CC BY 4.0", "page_url": "https://commons.wikimedia.org/x"}
    shots = [{"kind": "photo", "attribution": a}, {"kind": "photo", "attribution": a},
             {"kind": "stock", "attribution": {"author": "x"}}, {"kind": "card", "attribution": None}]
    assert photo_credits(shots) == ["MadCow311 (CC BY 4.0) https://commons.wikimedia.org/x"]
