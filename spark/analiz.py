"""Keşifsel veri analizi (Spark).

Her groupBy + agg işlemi bir MapReduce adımıdır: Spark satırları anahtara göre
dağıtır (map/shuffle), her anahtarın değerlerini toplar (reduce).
"""
from pyspark.sql import Window
from pyspark.sql import functions as F


def genel_ozet(p):
    """Matrisin boyutu ve doluluğu (slayt 8, 15-17)."""
    r = p.agg(F.countDistinct("user_id").alias("kullanici"),
              F.countDistinct("book_id").alias("kitap"),
              F.count("*").alias("puan"),
              F.avg("rating").alias("ortalama")).first()
    d = r.asDict()
    d["doluluk"] = d["puan"] / (d["kullanici"] * d["kitap"])
    return d


def puan_dagilimi(p):
    """Kaç tane 1, 2, 3, 4, 5 yıldız verilmiş."""
    toplam = p.count()
    return [(int(r["yildiz"]), r["n"], r["n"] / toplam)
            for r in p.groupBy(F.round("rating").alias("yildiz")).agg(F.count("*").alias("n"))
            .orderBy("yildiz").collect()]


def kisi_basi(p):
    """Kullanıcı başına puan sayısı: en az, ortanca, ortalama, en çok."""
    k = p.groupBy("user_id").agg(F.count("*").alias("n"))
    r = k.agg(F.min("n"), F.expr("percentile_approx(n, 0.5)"), F.avg("n"), F.max("n")).first()
    return tuple(r)


def uzun_kuyruk(p):
    """Puanların ne kadarı en popüler kitaplara gidiyor? (slayt 11-14)

    Kitaplar puan sayısına göre sıralanır; en popüler %1, %10 ve %50'nin
    toplam puanlardaki payı hesaplanır.
    """
    k = p.groupBy("book_id").agg(F.count("*").alias("n"))
    w = Window.orderBy(F.desc("n")).rowsBetween(Window.unboundedPreceding, 0)
    toplam = p.count()
    n_kitap = k.count()
    sirali = (k.withColumn("sira", F.row_number().over(Window.orderBy(F.desc("n"))))
              .withColumn("birikimli", F.sum("n").over(w)))
    sonuc = {}
    for oran in (0.01, 0.10, 0.50):
        sinir = int(n_kitap * oran)
        sonuc[oran] = sirali.filter(F.col("sira") == sinir).first()["birikimli"] / toplam
    en_az, en_cok = k.agg(F.min("n"), F.max("n")).first()
    return sonuc, en_az, en_cok


def en_populer(p, kitaplar, n=5):
    """En çok puanlanan n kitap ve ortalama puanları."""
    return (p.groupBy("book_id").agg(F.count("*").alias("n"), F.avg("rating").alias("ort"))
            .join(kitaplar, "book_id").orderBy(F.desc("n")).limit(n)
            .select("title", "author", "n", "ort").collect())
