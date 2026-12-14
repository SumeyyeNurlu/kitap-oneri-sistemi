"""Veriyi Spark ile okuma ve temizleme.

Şema elle verilir: Spark'ın türleri tahmin etmek için veriyi iki kez okumasını önler
ve hatalı satırların (sayı olmayan değerlerin) null olarak yakalanmasını sağlar.
"""
import os

from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StructField, StructType

PUAN_SEMASI = StructType([
    StructField("user_id", IntegerType()),
    StructField("book_id", IntegerType()),
    StructField("rating", IntegerType()),
])


def puanlari_oku(spark, klasor):
    return spark.read.csv(os.path.join(klasor, "ratings.csv"), header=True, schema=PUAN_SEMASI)


def kitaplari_oku(spark, klasor):
    return (spark.read.csv(os.path.join(klasor, "books.csv"), header=True, inferSchema=True,
                           quote='"', escape='"', multiLine=True)
            .select(F.col("book_id").cast("int"), F.col("goodreads_book_id").cast("int"),
                    "title", F.split("authors", ",")[0].alias("author"),
                    F.col("original_publication_year").cast("int").alias("year")))


def temizle(puanlar):
    """Eksik, aralık dışı ve tekrarlı kayıtları ayıklar.

    Döndürür: (temiz veri, her adımda kaç satır atıldığını gösteren rapor).
    Aynı kişi aynı kitaba birden fazla puan vermişse ortalaması alınır.
    """
    rapor = {"ham": puanlar.count()}
    p = puanlar.dropna()
    rapor["eksik_atilan"] = rapor["ham"] - p.count()
    n = p.count()
    p = p.filter(F.col("rating").between(1, 5))
    rapor["aralik_disi_atilan"] = n - p.count()
    n = p.count()
    p = p.groupBy("user_id", "book_id").agg(F.avg("rating").alias("rating"))
    rapor["tekrar_birlestirilen"] = n - p.count()
    rapor["temiz"] = p.count()
    return p, rapor
