"""Spark oturumu.

master = local[*]: Spark, bilgisayarın bütün çekirdeklerini ayrı işçiler gibi kullanır.
Aynı kod, master adresi değiştirilerek gerçek bir kümede (Hadoop/YARN, Databricks)
hiç değişmeden çalışır. Bu, Spark'ın büyük veri için asıl kazancıdır.
"""
import os
import sys

from pyspark.sql import SparkSession


def oturum_ac(ad="kitap-oneri", bellek="8g"):
    # İşçiler de sürücüyle aynı Python'u kullansın (sürüm uyuşmazlığını önler).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName(ad)
        .master("local[*]")
        .config("spark.driver.memory", bellek)
        .config("spark.sql.shuffle.partitions", "40")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoint-kitap")
    return spark
