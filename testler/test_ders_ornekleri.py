"""Kodun, ders slaytlarındaki elle çözülmüş örneklerle aynı sonucu verdiğini doğrular.

Çalıştırmak için (proje klasöründe):  python3 -m unittest discover testler -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from oneri.benzerlik import cevir, kosinus, merkezle, tum_benzerlikler  # noqa: E402
from oneri.modeller import KullaniciKullaniciCF, UrunUrunCF  # noqa: E402


class KullaniciKullaniciOrnegi(unittest.TestCase):
    """Slayt 57: 'User-Based Collaborative Filtering: Solved Numerical Example'."""

    puanlar = {
        "A": {"Brooklyn Nine-Nine": 5, "Silicon Valley": 2, "Fargo": 5},
        "B": {"Brooklyn Nine-Nine": 3, "Silicon Valley": 2, "Fargo": 1},
        "C": {"Brooklyn Nine-Nine": 4, "Silicon Valley": 2},
    }

    def test_merkezleme(self):
        m = merkezle(self.puanlar)
        self.assertEqual(m["C"], {"Brooklyn Nine-Nine": 1, "Silicon Valley": -1})
        self.assertEqual(m["A"], {"Brooklyn Nine-Nine": 1, "Silicon Valley": -2, "Fargo": 1})

    def test_benzerlikler(self):
        m = merkezle(self.puanlar)
        self.assertAlmostEqual(kosinus(m["C"], m["A"]), 0.87, places=2)
        self.assertAlmostEqual(kosinus(m["C"], m["B"]), 0.50, places=2)

    def test_mapreduce_dogrudan_hesapla_ayni(self):
        m = merkezle(self.puanlar)
        b = tum_benzerlikler(self.puanlar)
        self.assertAlmostEqual(b["C"]["A"], kosinus(m["C"], m["A"]))

    def test_tahmin(self):
        model = KullaniciKullaniciCF(k=2).egit(self.puanlar)
        self.assertAlmostEqual(model.tahmin("C", "Fargo"), 3.27, places=2)


class UrunUrunAlistirmasi(unittest.TestCase):
    """Slayt 58-59: 'Item-Item Collaborative Filtering: Practice Worksheet'."""

    filmler = {  # satır = film, sütun = kullanıcı
        "A": {"1": 5, "2": 2, "5": 5},
        "B": {"1": 4, "2": 1, "3": 5, "4": 4},
        "C": {"2": 5, "3": 2, "4": 2, "5": 3},
        "D": {"1": 5, "3": 2, "4": 5, "5": 4},
    }

    def test_benzerlikler(self):
        b = tum_benzerlikler(self.filmler)
        self.assertAlmostEqual(b["A"]["B"], 0.75, places=2)
        self.assertAlmostEqual(b["A"]["C"], -0.67, places=2)
        self.assertAlmostEqual(b["A"]["D"], 0.17, places=2)

    def test_tahmin(self):
        model = UrunUrunCF(k=2).egit(cevir(self.filmler))
        self.assertAlmostEqual(model.tahmin("4", "A"), 4.18, places=2)


class UrunUrunSlaytOrnegi(unittest.TestCase):
    """Slayt 52-56: 6 film × 12 kullanıcı. Kullanıcı 5'in film 1'e puanı tahmini."""

    filmler = {
        "1": {"1": 1, "3": 3, "6": 5, "9": 5, "11": 4},
        "2": {"3": 5, "4": 4, "7": 4, "10": 2, "11": 1, "12": 3},
        "3": {"1": 2, "2": 4, "4": 1, "5": 2, "7": 3, "9": 4, "10": 3, "11": 5},
        "4": {"2": 2, "3": 4, "5": 5, "8": 4, "11": 2},
        "5": {"3": 4, "4": 3, "5": 4, "6": 2, "11": 2, "12": 5},
        "6": {"1": 1, "3": 3, "5": 3, "8": 2, "11": 4},
    }

    def test_benzerlikler(self):
        b = tum_benzerlikler(self.filmler)
        beklenen = {"2": -0.18, "3": 0.41, "4": -0.10, "5": -0.31, "6": 0.59}
        for film, deger in beklenen.items():
            self.assertAlmostEqual(b["1"][film], deger, places=2, msg=f"sim(1,{film})")

    def test_tahmin(self):
        model = UrunUrunCF(k=2).egit(cevir(self.filmler))
        # slayt 56: (0.41·2 + 0.59·3) / (0.41 + 0.59) ≈ 2.6
        self.assertAlmostEqual(model.tahmin("5", "1"), 2.6, places=1)


if __name__ == "__main__":
    unittest.main()
