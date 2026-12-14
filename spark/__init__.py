"""PySpark bölümü: 6 milyon puanın TAMAMI üzerinde, örneklem olmadan.

Projenin ilk bölümü (oneri/) dersteki algoritmayı sıfırdan, düz Python ile yazar ve
ders örnekleriyle doğrular. Bu bölüm aynı problemi büyük veri araçlarıyla çözer:

    oturum.py      Spark oturumu (yerel kümede, bilgisayarın bütün çekirdekleriyle)
    temizleme.py   Okuma, şema, eksik/hatalı/tekrarlı kayıtları ayıklama
    analiz.py      Keşifsel analiz: seyreklik, puan dağılımı, uzun kuyruk
    modeller.py    Temel modeller ve ALS (makine öğrenmesi, matris ayrıştırma)
    turler.py      ALS kitap vektörleri üzerinde K-Means: türleri kendiliğinden bulma

Ders atıfları: slayt 8 (Why Big Data?), 11-14 (uzun kuyruk), 15-17 (fayda matrisi),
18 (değerlendirme). ALS ve K-Means, öneri sistemlerinde "model tabanlı" yaklaşımın
büyük veride kullanılan biçimidir; groupBy/agg işlemleri MapReduce kalıbıdır.
"""
