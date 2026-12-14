"""Veriyi okuma, örnekleme, bölme ve özetleme.

Veri seti: goodbooks-10k (Goodreads sitesinden derlenmiş, Zygmunt Zając).
53.424 kullanıcının 10.000 kitaba verdiği yaklaşık 6 milyon puan (1-5 yıldız).

Ders atıfları:
- Slayt 15-17: fayda matrisi. Okunan veri {kullanıcı: {kitap: puan}} biçimine çevrilir.
- Slayt 8: "Why Big Data?". Veri tek bilgisayarda bütün hâlinde işlenemeyecek kadar
  büyüktür; bu yüzden rastgele kullanıcı örneklemi alınır (orneklem_al). Matrisin
  büyük kısmı boştur; ozet() bu oranı ölçer.
- Slayt 18: "Problems to tackle: 3. Evaluation". Değerlendirmek için veri,
  eğitim ve test olarak ayrılır.
"""
import csv
import os
import random
from collections import defaultdict


def goodbooks_oku(klasor):
    """ratings.csv dosyasını okur: her satır 'user_id,book_id,rating'."""
    kayitlar = []
    with open(os.path.join(klasor, "ratings.csv"), encoding="utf-8") as f:
        okuyucu = csv.reader(f)
        next(okuyucu)  # başlık satırı
        for k, b, p in okuyucu:
            kayitlar.append((k, b, float(p)))
    return kayitlar


def kitap_adlari(klasor):
    """books.csv dosyasından kitap_id → 'Kitap adı (Yazar)'."""
    adlar = {}
    with open(os.path.join(klasor, "books.csv"), encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            yazar = satir["authors"].split(",")[0]
            adlar[satir["book_id"]] = f"{satir['title']} ({yazar})"
    return adlar


def orneklem_al(kayitlar, n_kullanici=2000, tohum=42):
    """Rastgele n_kullanici kişi seçer ve yalnız onların puanlarını tutar.

    Bütün veri (53 bin kişi, 6 milyon puan) bir dizüstü bilgisayarda saf Python ile
    benzerlik hesabı için fazla büyüktür. Rastgele kullanıcı örneklemi, kitap
    dağılımını bozmadan veriyi küçültür (slayt 8). Sabit tohum = her seferinde aynı örneklem.
    """
    kullanicilar = sorted({k for k, _, _ in kayitlar}, key=int)
    secilen = set(random.Random(tohum).sample(kullanicilar, n_kullanici))
    return [r for r in kayitlar if r[0] in secilen]


def matrise_cevir(kayitlar):
    """[(kullanıcı, kitap, puan)] → {kullanıcı: {kitap: puan}} (seyrek fayda matrisi)."""
    m = defaultdict(dict)
    for k, b, p in kayitlar:
        m[k][b] = p
    return dict(m)


def egitim_test_bol(kayitlar, test_orani=0.2, tohum=42):
    """Puanları rastgele karıştırıp %80 eğitim, %20 test olarak böler.

    Sabit tohum, sonuçların her çalıştırmada aynı çıkmasını sağlar.
    Testteki puanlar modele gösterilmez, sonra tahminle karşılaştırılır.
    """
    karisik = kayitlar[:]
    random.Random(tohum).shuffle(karisik)
    n_test = int(len(karisik) * test_orani)
    return matrise_cevir(karisik[n_test:]), karisik[:n_test]


def ozet(puanlar):
    """Matrisin boyutu ve doluluk oranı (slayt 8: seyrek ve büyük veri)."""
    n_kul = len(puanlar)
    kitaplar = {b for v in puanlar.values() for b in v}
    n_puan = sum(len(v) for v in puanlar.values())
    return {
        "kullanici": n_kul,
        "kitap": len(kitaplar),
        "puan": n_puan,
        "doluluk": n_puan / (n_kul * len(kitaplar)),
    }
