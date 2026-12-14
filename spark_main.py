"""Projenin PySpark bölümü: 6 milyon puanın TAMAMI, örneklem yok.

Kullanım (proje klasöründe):
    pip install -r requirements.txt     # pyspark; Java 17 veya 21 gerekir
    python spark_main.py                # yaklaşık 10-15 dakika (10 çekirdekli dizüstü)

Adımlar:
    1. Okuma ve temizleme                                  (slayt 15-17)
    2. Keşifsel analiz: seyreklik, dağılım, uzun kuyruk     (slayt 8, 11-14)
    3. Temel modeller + ALS, %80 eğitim / %20 test          (slayt 18)
    4. Aynı 2.000 kişilik örneklemde: ALS vs bizim ürün-ürün CF
    5. K-Means ile kitap türlerini kendiliğinden bulma
    6. Örnek bir okura ALS önerileri
Çıktı ekrana ve spark_sonuclar.txt dosyasına yazılır.
"""
import argparse
import os
import sys
import time

from pyspark.sql import functions as F

from oneri.degerlendirme import hatalar, mae as py_mae, rmse as py_rmse
from oneri.modeller import UrunUrunCF
from oneri.veri import egitim_test_bol, goodbooks_oku, orneklem_al
from spark import analiz, modeller, turler
from spark.oturum import oturum_ac
from spark.temizleme import kitaplari_oku, puanlari_oku, temizle


class Yazici:
    def __init__(self, yol):
        self.f = open(yol, "w", encoding="utf-8")

    def __call__(self, metin=""):
        print(metin, flush=True)
        self.f.write(metin + "\n")
        self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=os.path.join(os.path.dirname(__file__) or ".", "veri", "goodbooks"))
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--hizli", action="store_true", help="ALS ayarı ve k seçimi olmadan")
    args = ap.parse_args()
    yaz = Yazici("spark_sonuclar.txt")
    baslangic = time.time()
    baslik = lambda m: yaz(f"\n=== {m} ===")

    spark = oturum_ac()
    yaz(f"Spark {spark.version}, yerel küme, {spark.sparkContext.defaultParallelism} çekirdek")

    baslik("1. Okuma ve temizleme")
    t0 = time.time()
    p, rapor = temizle(puanlari_oku(spark, args.veri))
    p = p.cache()
    kitaplar = kitaplari_oku(spark, args.veri).cache()
    yaz(f"Ham satır: {rapor['ham']:,}")
    yaz(f"Eksik/bozuk değerli satır atıldı: {rapor['eksik_atilan']:,}")
    yaz(f"1-5 aralığı dışında puan atıldı: {rapor['aralik_disi_atilan']:,}")
    yaz(f"Tekrarlı (aynı kişi + aynı kitap) birleştirildi: {rapor['tekrar_birlestirilen']:,}")
    yaz(f"Temiz satır: {rapor['temiz']:,}   ({time.time() - t0:.0f} sn)")

    baslik("2. Keşifsel analiz (slayt 8, 11-14)")
    o = analiz.genel_ozet(p)
    yaz(f"{o['kullanici']:,} okur × {o['kitap']:,} kitap, {o['puan']:,} puan, ortalama {o['ortalama']:.2f} yıldız")
    yaz(f"Fayda matrisi: {o['kullanici'] * o['kitap']:,} hücre, dolu %{o['doluluk'] * 100:.2f}, boş %{(1 - o['doluluk']) * 100:.2f}")
    yaz("Puan dağılımı: " + ", ".join(f"{y}★ %{pay * 100:.1f}" for y, _, pay in analiz.puan_dagilimi(p)))
    mn, med, ort, mx = analiz.kisi_basi(p)
    yaz(f"Okur başına puan: en az {mn}, ortanca {med}, ortalama {ort:.0f}, en çok {mx}")
    kuyruk, kmin, kmax = analiz.uzun_kuyruk(p)
    yaz(f"Kitap başına puan: en az {kmin}, en çok {kmax:,}")
    yaz("Uzun kuyruk: en popüler %1 kitap puanların %{:.1f}'ini, %10'u %{:.1f}'ini, %50'si %{:.1f}'ini alıyor"
        .format(kuyruk[0.01] * 100, kuyruk[0.10] * 100, kuyruk[0.50] * 100))
    yaz("En çok puanlanan 5 kitap:")
    for r in analiz.en_populer(p, kitaplar):
        yaz(f"  {r['n']:>6,} puan, ort. {r['ort']:.2f}  {r['title']} ({r['author']})")

    baslik("3. Modeller: bütün veri, %80 eğitim / %20 test (slayt 18)")
    egitim, test = p.randomSplit([0.8, 0.2], seed=args.tohum)
    egitim = egitim.cache(); test = test.cache()
    yaz(f"Eğitim: {egitim.count():,} puan, test: {test.count():,} puan")
    sonuc = modeller.temel_modeller(egitim, test)
    if args.hizli:
        rank, reg = 30, 0.1
    else:
        yaz("ALS ayarı (eğitimin %10'u doğrulama, test kullanılmaz):")
        rank, reg = modeller.als_ayarla(egitim, tohum=args.tohum, yaz=yaz)
    t0 = time.time()
    als = modeller.als_kur(rank, reg, tohum=args.tohum).fit(egitim)
    sonuc[f"ALS (rank={rank}, reg={reg})"] = modeller.hatalari_olc(als.transform(test))
    yaz(f"Seçilen ALS eğitildi: {time.time() - t0:.0f} sn")
    yaz(f"{'Model':<30}{'RMSE':>8}{'MAE':>8}")
    for ad, (r, m) in sonuc.items():
        yaz(f"{ad:<30}{r:>8.3f}{m:>8.3f}")

    baslik("4. Aynı 2.000 kişilik örneklemde: ALS ve bizim ürün-ürün CF")
    py_kayit = orneklem_al(goodbooks_oku(args.veri), n_kullanici=2000, tohum=args.tohum)
    py_egitim, py_test = egitim_test_bol(py_kayit, tohum=args.tohum)
    t0 = time.time()
    h = hatalar(UrunUrunCF(k=30).egit(py_egitim), py_test)
    yaz(f"Ürün-ürün CF (düz Python)      RMSE {py_rmse(h):.3f}  MAE {py_mae(h):.3f}  ({time.time() - t0:.0f} sn)")
    sema = "user_id int, book_id int, rating double"
    s_egitim = spark.createDataFrame([(int(k), int(b), float(r)) for k, v in py_egitim.items() for b, r in v.items()], sema)
    s_test = spark.createDataFrame([(int(k), int(b), float(r)) for k, b, r in py_test], sema)
    t0 = time.time()
    tahmin = modeller.als_kur(rank, reg, tohum=args.tohum).fit(s_egitim).transform(s_test)
    r, m = modeller.hatalari_olc(tahmin)
    yaz(f"ALS (Spark, aynı ayarlar)       RMSE {r:.3f}  MAE {m:.3f}  ({time.time() - t0:.0f} sn)")
    yaz(f"Not: ALS'nin tahmin edemediği (eğitimde hiç görmediği kitap) {len(py_test) - tahmin.count()} test puanı dışarıda kaldı.")

    baslik("5. Makine öğrenmesiyle türler: ALS kitap vektörleri + K-Means")
    vektor = turler.kitap_vektorleri(als).cache()
    yaz(f"{vektor.count():,} kitap, her biri {rank} sayılık vektör")
    if args.hizli:
        from pyspark.ml.clustering import KMeans
        k = 12
        km = KMeans(k=k, seed=args.tohum, distanceMeasure="cosine", maxIter=50).fit(vektor)
    else:
        yaz("Küme sayısı seçimi (siluet, kosinüs):")
        _, k, km = turler.k_sec(vektor, tohum=args.tohum, yaz=yaz)
    kume_of = {r["book_id"]: r["prediction"] for r in km.transform(vektor).select("book_id", "prediction").collect()}
    etiket_of = turler.etiketler(spark, args.veri, kitaplar)
    tur_of = {b: turler.ana_tur(e) for b, e in etiket_of.items()}
    saf, rast, n = turler.saflik(kume_of, tur_of, tohum=args.tohum)
    yaz(f"Seçilen k = {k}. Türü belli {n:,} kitapta saflık: model %{saf * 100:.1f}, rastgele kümeler %{rast * 100:.1f}")
    populerlik = {r["book_id"]: r["n"] for r in p.groupBy("book_id").agg(F.count("*").alias("n")).collect()}
    adlar = {r["book_id"]: f"{r['title']} ({r['author']})" for r in kitaplar.collect()}
    yaz("Kümeler (boyut | en ayırt edici etiketler | en popüler kitaplar):")
    for boyut, kid, ayirt, ornek in turler.kume_ozetleri(kume_of, etiket_of, populerlik, adlar):
        yaz(f"  Küme {kid:>2} ({boyut:>4} kitap) | {', '.join(ayirt) or '-'}")
        for o_ in ornek:
            yaz(f"        · {o_}")

    baslik("6. Örnek okur için ALS önerileri")
    okur = egitim.groupBy("user_id").count().filter("count >= 100").orderBy("user_id").first()["user_id"]
    sevdigi = (egitim.filter(F.col("user_id") == okur).orderBy(F.desc("rating"), "book_id").limit(5)
               .join(kitaplar, "book_id").select("title").collect())
    yaz(f"Okur {okur}'in 5 yıldız verdiği kitaplardan: " + "; ".join(r["title"] for r in sevdigi))
    okudu = {r["book_id"] for r in p.filter(F.col("user_id") == okur).select("book_id").collect()}
    oneriler = als.recommendForUserSubset(spark.createDataFrame([(okur,)], "user_id int"), 50).first()["recommendations"]
    yaz("ALS önerileri (okumadıkları arasından ilk 8):")
    for o_ in [o_ for o_ in oneriler if o_["book_id"] not in okudu][:8]:
        yaz(f"  {min(5.0, o_['rating']):.2f} ★  {adlar[o_['book_id']]}")

    yaz(f"\nToplam süre: {(time.time() - baslangic) / 60:.1f} dakika")
    spark.stop()


if __name__ == "__main__":
    sys.exit(main())
