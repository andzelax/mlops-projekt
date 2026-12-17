from src.wersja import WERSJA_API, pobierz_wersje


def test_pobierz_wersje():
    assert pobierz_wersje() == WERSJA_API
    assert pobierz_wersje() == "1.0.1"
