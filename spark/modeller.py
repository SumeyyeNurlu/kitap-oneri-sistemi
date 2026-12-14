"""Temel modeller ve ALS (Spark MLlib).

ALS (Alternating Least Squares, matris ayrıştırma):
Fayda matrisi R (kullanıcı × kitap), iki küçük matrisin çarpımıyla yaklaşık yazılır:
    R ≈ U · Vᵀ      U: her kullanıcı için r sayılık bir "zevk vektörü"
                    V: her kitap için r sayılık bir "özellik vektörü"
Tahmin = kullanıcı vektörü · kitap vektörü. ALS, U'yu sabit tutup V'yi, sonra V'yi
sabit tutup U'yu en küçük kareler ile çözer ve bunu sırayla tekrarlar. Her adım
kullanıcılara/kitaplara göre bağımsız parçalara bölünebildiği için Spark'ta dağıtık
çalışır. Dersteki işbirlikçi filtrelemenin "model tabanlı" (makine öğrenmesi) hâlidir.

Değerlendirme dersteki gibidir (slayt 18): eğitim/test ayrımı, RMSE ve MAE.
"""
import itertools
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F


def hatalari_olc(tahminler, sutun="prediction"):
    """RMSE ve MAE; tahminler 1-5 aralığına kırpılır."""
    t = tahminler.withColumn(sutun, F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col(sutun))))
    rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol=sutun).evaluate(t)
    mae = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol=sutun).evaluate(t)
    return rmse, mae


def temel_modeller(egitim, test):
    """Üç basit model: genel ortalama, kullanıcı ortalaması, kullanıcı + kitap sapması."""
    mu = egitim.agg(F.avg("rating")).first()[0]
    kul = egitim.groupBy("user_id").agg((F.avg("rating") - mu).alias("bu"))
    kit = (egitim.join(kul, "user_id")
           .groupBy("book_id").agg(F.avg(F.col("rating") - mu - F.col("bu")).alias("bi")))
    t = (test.join(kul, "user_id", "left").join(kit, "book_id", "left")
         .fillna(0.0, subset=["bu", "bi"])
         .withColumn("genel", F.lit(mu))
         .withColumn("kullanici", F.lit(mu) + F.col("bu"))
         .withColumn("kul_kitap", F.lit(mu) + F.col("bu") + F.col("bi"))
         .cache())
    sonuc = {
        "Genel ortalama": hatalari_olc(t, "genel"),
        "Okur ortalaması": hatalari_olc(t, "kullanici"),
        "Okur + kitap sapması": hatalari_olc(t, "kul_kitap"),
    }
    t.unpersist()
    return sonuc


def als_kur(rank, reg, iter_=12, tohum=42):
    return ALS(userCol="user_id", itemCol="book_id", ratingCol="rating",
               rank=rank, regParam=reg, maxIter=iter_, seed=tohum,
               coldStartStrategy="drop", nonnegative=False, checkpointInterval=4)


def als_ayarla(egitim, ranklar=(10, 30), regler=(0.05, 0.1), tohum=42, yaz=print):
    """Hiperparametre seçimi: eğitim verisinin %10'u doğrulama için ayrılır.

    Test verisi bu seçimde hiç kullanılmaz; yoksa test sonucu iyimser çıkar.
    """
    alt, dogrulama = egitim.randomSplit([0.9, 0.1], seed=tohum)
    alt.cache(); dogrulama.cache()
    en_iyi = None
    for rank, reg in itertools.product(ranklar, regler):
        t0 = time.time()
        model = als_kur(rank, reg, tohum=tohum).fit(alt)
        rmse, _ = hatalari_olc(model.transform(dogrulama))
        yaz(f"  rank = {rank:<3} regParam = {reg:<5} doğrulama RMSE = {rmse:.4f}  ({time.time() - t0:.0f} sn)")
        if en_iyi is None or rmse < en_iyi[0]:
            en_iyi = (rmse, rank, reg)
    alt.unpersist(); dogrulama.unpersist()
    return en_iyi[1], en_iyi[2]
