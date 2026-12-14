"""Öneri modelleri.

Hepsi aynı arayüzü kullanır:
    model.egit(puanlar)          # puanlar: {kullanıcı: {urun: puan}}
    model.tahmin(kullanici, urun) -> 1 ile 5 arasında bir sayı
    model.oneri_listesi(kullanici, n) -> en yüksek tahminli n ürün

Ders atıfları:
- Slayt 15-17: fayda matrisi (utility matrix). Görev, boş hücreleri tahmin etmektir.
- Slayt 36-45: kullanıcı-kullanıcı işbirlikçi filtreleme algoritması.
- Slayt 46-49: ürün-ürün işbirlikçi filtreleme ("flip rows/columns").
- Slayt 52-59: çözümlü örnekler. testler/ klasörü bu örnekleri doğrular.
"""
import heapq

from .benzerlik import cevir, merkezle, ortalamalar, tum_benzerlikler


def sinirla(x, alt=1.0, ust=5.0):
    return max(alt, min(ust, x))


class TemelModel:
    ad = "Temel"

    def egit(self, puanlar):
        self.puanlar = puanlar
        self.kul_ort = ortalamalar(puanlar)
        tum = [p for v in puanlar.values() for p in v.values()]
        self.genel_ort = sum(tum) / len(tum)
        self.tum_urunler = {f for v in puanlar.values() for f in v}
        return self

    def tahmin(self, kullanici, urun):
        raise NotImplementedError

    def oneri_listesi(self, kullanici, n=10, en_az_puan=1):
        """Kullanıcının puanlamadığı ürünler arasından en yüksek tahminli n ürün.

        en_az_puan: yalnız en az bu kadar kişinin puanladığı ürünler önerilir.
        Uzun kuyruktaki (slayt 11-14) çok az puanlanmış ürünlerin tahmini tek bir
        benzer ürüne dayanır ve güvenilmezdir; bu eşik onları ayıklar.
        """
        sayi = {}
        for v in self.puanlar.values():
            for f in v:
                sayi[f] = sayi.get(f, 0) + 1
        puanladi = self.puanlar.get(kullanici, {})
        adaylar = ((self.tahmin(kullanici, f), f) for f in self.tum_urunler
                   if f not in puanladi and sayi[f] >= en_az_puan)
        return heapq.nlargest(n, adaylar)


class OrtalamaModeli(TemelModel):
    """Karşılaştırma için en basit model: herkese kendi ortalama puanını tahmin et."""
    ad = "Kullanıcı ortalaması (temel)"

    def tahmin(self, kullanici, urun):
        return self.kul_ort.get(kullanici, self.genel_ort)


class KullaniciKullaniciCF(TemelModel):
    """Slayt 36-45 ve slayt 57'deki çözümlü örnek.

    0. Puanları merkezle, eksikleri 0 say (slayt 41-42).
    1. Ürünü puanlamış, kullanıcıya en benzer k kişiyi bul (komşuluk N, slayt 42).
    2. Komşuların merkezlenmiş puanlarının benzerlikle ağırlıklı ortalamasını al
       (slayt 44), kullanıcının ortalamasını geri ekle (slayt 57).
    """
    ad = "Kullanıcı-kullanıcı CF"

    def __init__(self, k=30):  # slayt 42: "threshold to top k (e.g. k = 30)"
        self.k = k

    def egit(self, puanlar):
        super().egit(puanlar)
        self.merkez = merkezle(puanlar)
        self.benz = tum_benzerlikler(puanlar)
        self.urun_puanlayanlar = cevir(puanlar)
        return self

    def tahmin(self, kullanici, urun):
        if kullanici not in self.puanlar:
            return self.genel_ort
        benz = self.benz.get(kullanici, {})
        adaylar = []
        for v in self.urun_puanlayanlar.get(urun, {}):
            s = benz.get(v, 0.0)
            if v != kullanici and s > 0:
                adaylar.append((s, v))
        komsular = heapq.nlargest(self.k, adaylar)
        if not komsular:
            return self.kul_ort[kullanici]
        pay = sum(s * self.merkez[v][urun] for s, v in komsular)
        payda = sum(s for s, _ in komsular)
        return sinirla(self.kul_ort[kullanici] + pay / payda)


class UrunUrunCF(TemelModel):
    """Slayt 46-49 ve slayt 52-56'daki örnek.

    Aynı yöntem, matris çevrilerek uygulanır: benzer kullanıcılar yerine benzer
    ürünler bulunur. Kullanıcının o benzer ürünlere verdiği puanların ağırlıklı
    ortalaması alınır (slayt 56: utility(1,5) = (0.41·2 + 0.59·3) / (0.41 + 0.59)).
    """
    ad = "Ürün-ürün CF"

    def __init__(self, k=30):
        self.k = k

    def egit(self, puanlar):
        super().egit(puanlar)
        self.benz = tum_benzerlikler(cevir(puanlar))
        return self

    def tahmin(self, kullanici, urun):
        puanladiklari = self.puanlar.get(kullanici)
        if not puanladiklari:
            return self.genel_ort
        benz = self.benz.get(urun, {})
        adaylar = []
        for j in puanladiklari:
            s = benz.get(j, 0.0)
            if j != urun and s > 0:
                adaylar.append((s, j))
        komsular = heapq.nlargest(self.k, adaylar)
        if not komsular:
            return self.kul_ort[kullanici]
        pay = sum(s * puanladiklari[j] for s, j in komsular)
        payda = sum(s for s, _ in komsular)
        return sinirla(pay / payda)
