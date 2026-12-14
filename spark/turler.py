"""Makine öğrenmesiyle kitap türlerini bulma (K-Means kümeleme).

ALS her kitaba r sayılık bir vektör verir. Bu vektörler yalnızca PUANLARDAN öğrenilir:
model kitabın türünü, konusunu, yazarını hiç görmez. Aynı kişilerin sevdiği kitaplar
benzer vektörler alır. Bu vektörleri K-Means ile gruplayınca türler kendiliğinden
ortaya çıkıyor mu? Bunu Goodreads okurlarının kitaplara verdiği etiketlerle
(fantasy, mystery, romance...) kontrol ediyoruz. Etiketler modele hiç verilmez,
yalnızca sonucu yorumlamak ve ölçmek için kullanılır.

Ölçü: saflık (purity). Her kitabın ana türü, aşağıdaki tür etiketlerinden en çok
kullanılanıdır. Bir kümenin saflığı = en kalabalık türün o kümedeki payı.
Karşılaştırma için aynı küme boyutlarıyla rastgele dağıtılmış kümelerin saflığı da
hesaplanır: model rastgeleden belirgin biçimde iyiyse türleri gerçekten bulmuştur.
"""
import os
import random
from collections import Counter, defaultdict

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import Normalizer
from pyspark.ml.functions import array_to_vector
from pyspark.sql import Window
from pyspark.sql import functions as F

TURLER = ["fantasy", "science-fiction", "mystery", "thriller", "horror", "romance",
          "young-adult", "classics", "historical-fiction", "non-fiction", "biography",
          "graphic-novels", "childrens", "poetry", "self-help", "philosophy", "chick-lit",
          "paranormal", "dystopian", "humor"]


# Tür bilgisi taşımayan, okurların kişisel raf etiketleri: kümeleri anlatırken gösterilmez.
GENEL_ETIKETLER = {"to-read", "currently-reading", "owned", "favorites", "favourites", "default",
                   "books-i-own", "owned-books", "my-books", "my-library", "library", "kindle",
                   "ebook", "ebooks", "e-book", "book-club", "re-read", "fiction", "own",
                   "i-own", "wish-list", "to-buy", "audiobook", "audiobooks", "audio", "series"}


def kitap_vektorleri(als_modeli):
    """ALS kitap vektörlerini birim uzunluğa getirir (kosinüs benzerliğiyle uyumlu)."""
    v = als_modeli.itemFactors.select(F.col("id").alias("book_id"),
                                      array_to_vector("features").alias("ham"))
    return Normalizer(inputCol="ham", outputCol="features", p=2.0).transform(v).select("book_id", "features")


def k_sec(vektorler, adaylar=(8, 10, 12, 15, 20), tohum=42, yaz=print):
    """Siluet skoruna göre küme sayısı seçer (yüksek = kümeler daha belirgin)."""
    deg = ClusteringEvaluator(distanceMeasure="cosine")
    en_iyi = None
    for k in adaylar:
        m = KMeans(k=k, seed=tohum, distanceMeasure="cosine", maxIter=50).fit(vektorler)
        s = deg.evaluate(m.transform(vektorler))
        yaz(f"  k = {k:<3} siluet = {s:.3f}")
        if en_iyi is None or s > en_iyi[0]:
            en_iyi = (s, k, m)
    return en_iyi


def etiketler(spark, klasor, kitaplar, ilk_n=15):
    """Her kitabın en çok kullanılan ilk_n etiketi: {book_id: {etiket: sayı}}."""
    bt = spark.read.csv(os.path.join(klasor, "book_tags.csv"), header=True, inferSchema=True)
    tg = spark.read.csv(os.path.join(klasor, "tags.csv"), header=True, inferSchema=True)
    w = Window.partitionBy("goodreads_book_id").orderBy(F.desc("count"))
    ust = (bt.filter(F.col("count") > 0).withColumn("sira", F.row_number().over(w))
           .filter(F.col("sira") <= ilk_n).join(tg, "tag_id")
           .join(kitaplar.select("book_id", "goodreads_book_id"), "goodreads_book_id"))
    sonuc = defaultdict(dict)
    for r in ust.select("book_id", "tag_name", "count").collect():
        sonuc[r["book_id"]][r["tag_name"]] = r["count"]
    return sonuc


def ana_tur(etiket_sozlugu):
    adaylar = [(etiket_sozlugu[t], t) for t in TURLER if t in etiket_sozlugu]
    return max(adaylar)[1] if adaylar else None


def saflik(kume_of, tur_of, tohum=42):
    """Modelin saflığı ve rastgele kümelerin saflığı."""
    kitaplar = [b for b in kume_of if tur_of.get(b)]

    def hesapla(atama):
        gruplar = defaultdict(Counter)
        for b in kitaplar:
            gruplar[atama[b]][tur_of[b]] += 1
        return sum(c.most_common(1)[0][1] for c in gruplar.values()) / len(kitaplar)

    model = hesapla(kume_of)
    etiketler_ = [kume_of[b] for b in kitaplar]
    random.Random(tohum).shuffle(etiketler_)
    rastgele = hesapla(dict(zip(kitaplar, etiketler_)))
    return model, rastgele, len(kitaplar)


def kume_ozetleri(kume_of, etiket_of, populerlik, adlar, en_az_pay=0.25):
    """Her küme için: boyut, en ayırt edici 3 etiket, en popüler 3 kitap.

    Ayırt edicilik (lift) = etiketin kümedeki payı / bütün kitaplardaki payı.
    "to-read", "favorites" gibi her yerde geçen etiketlerin lift'i ≈ 1 olduğu için
    kendiliğinden elenir.
    """
    genel = Counter(t for b in kume_of for t in etiket_of.get(b, {}))
    n_genel = len(kume_of)
    uyeler = defaultdict(list)
    for b, k in kume_of.items():
        uyeler[k].append(b)
    ozet = []
    for k, bl in uyeler.items():
        say = Counter(t for b in bl for t in etiket_of.get(b, {}))
        aday = [((c / len(bl)) / (genel[t] / n_genel), t, c / len(bl))
                for t, c in say.items() if c / len(bl) >= en_az_pay and t not in GENEL_ETIKETLER]
        ayirt = [t for _, t, _ in sorted(aday, reverse=True)[:3]]
        ornek = sorted(bl, key=lambda b: -populerlik.get(b, 0))[:3]
        ozet.append((len(bl), k, ayirt, [adlar[b] for b in ornek]))
    return sorted(ozet, reverse=True)
