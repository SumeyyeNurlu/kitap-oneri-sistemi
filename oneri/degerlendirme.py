"""Modelleri değerlendirme ve istatistiksel karşılaştırma.

Ders atıfları:
- Slayt 18: "Problems to tackle: 3. Evaluation". Tahminler ne kadar doğru?
- Slayt 50-51: "Item-item often works better than user-user". Bu iddia
  burada gerçek veride hipotez testiyle sınanır.
- Dersin genel haritasındaki "Large Scale Hypothesis Testing" konusu:
  eşleştirilmiş test ve birden çok karşılaştırma için Bonferroni düzeltmesi.
"""
from math import erfc, sqrt


def hatalar(model, test):
    """Her test puanı için (gerçek − tahmin)."""
    return [p - model.tahmin(k, f) for k, f, p in test]


def rmse(h):
    """Kök ortalama kare hata: büyük hataları daha çok cezalandırır."""
    return sqrt(sum(e * e for e in h) / len(h))


def mae(h):
    """Ortalama mutlak hata: tahmin ortalamada kaç yıldız şaşıyor."""
    return sum(abs(e) for e in h) / len(h)


def eslestirilmis_test(hata_a, hata_b):
    """İki model aynı test puanlarında mı farklı başarıda?

    H0 (sıfır hipotezi): iki modelin ortalama kare hatası aynıdır.
    Her test puanı için d = hata_a² − hata_b² alınır. d'nin ortalaması 0'dan
    anlamlı biçimde farklı mı diye bakılır. Örnek çok büyük olduğu için
    (n = 20.000) t istatistiği normal dağılıma yaklaşır. p-değeri iki yönlüdür.

    Döndürür: (ortalama fark, t istatistiği, p-değeri)
    """
    d = [a * a - b * b for a, b in zip(hata_a, hata_b)]
    n = len(d)
    ort = sum(d) / n
    sd = sqrt(sum((x - ort) ** 2 for x in d) / (n - 1))
    t = ort / (sd / sqrt(n))
    p = erfc(abs(t) / sqrt(2))
    return ort, t, p


def bonferroni(alfa, karsilastirma_sayisi):
    """Birden çok test yapınca yanlış alarm riskini düşürür: eşik = alfa / m."""
    return alfa / karsilastirma_sayisi
