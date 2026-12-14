# Kitap Öneri Sistemi: 6 Milyon Puan, PySpark ve Makine Öğrenmesi

**Big Data (Büyük Veriye Giriş) · Dönem Projesi** · Sümeyye Nurlu · G231210053

## 1. Amaç
Ders 11'de (*Recommender Systems Part 1*) işlenen öneri sistemlerini gerçek ve büyük bir veri setinde uygulamak:
1. Okurların okumadığı kitaplara kaç puan vereceklerini tahmin etmek,
2. Dersteki *"ürün-ürün genelde daha iyi çalışır"* (slayt 50-51) iddiasını hipotez testiyle sınamak,
3. 6 milyon puanın **tamamını** PySpark ile işlemek ve makine öğrenmesi modeli (ALS) kurmak,
4. Makine öğrenmesiyle (K-Means) kitap türlerini, türler modele hiç verilmeden bulmak.

Proje iki bölümden oluşur:

| Bölüm | Ne | Veri | Araç |
|---|---|---|---|
| **A. Sıfırdan algoritma** | Dersteki işbirlikçi filtrelemeyi kendim yazdım, ders örnekleriyle doğruladım | 2.000 okurluk rastgele örneklem (222 bin puan) | Düz Python, kütüphane yok |
| **B. Büyük veri** | Temizleme, analiz, ALS, K-Means | **6 milyon puanın tamamı** | PySpark (Spark MLlib) |

## 2. Veri
**goodbooks-10k** (Goodreads sitesinden derlenmiş, Zygmunt Zając, https://github.com/zygmuntz/goodbooks-10k).

| | |
|---|---|
| Puan | **5.976.479** (1-5 yıldız) |
| Okur × kitap | 53.424 × 10.000 = 534 milyon hücre |
| Fayda matrisinin dolu kısmı | **%1,12** (boş: %98,88) |
| Okur başına puan | en az 19, ortanca 111, en çok 200 |
| Kitap başına puan | en az 8, en çok 22.806 (*The Hunger Games*) |
| Puan dağılımı | 1★ %2,1 · 2★ %6,0 · 3★ %22,9 · 4★ %35,8 · 5★ %33,2 |
| **Uzun kuyruk** (slayt 11-14) | En popüler %1 kitap puanların %17'sini, **%10'u %53'ünü** alıyor |

**Temizleme (Spark):** şema elle verildi; eksik değer, 1-5 dışı puan ve aynı okur + aynı kitap tekrarı kontrol edildi. Üçü de 0 çıktı: veri temiz.

## 3. Yöntem ve ders atıfları
"Slayt N" = `11-Recommender_System_Part1_with_Example-v2.pdf` dosyasının N. sayfası.

### A. Sıfırdan algoritma (`oneri/`, `main.py`)
| Dosya | Ne yapar | Ders |
|---|---|---|
| `oneri/veri.py` | Okuma, örneklem, fayda matrisi, %80/%20 bölme | Slayt 8, 15-18 |
| `oneri/benzerlik.py` | Ortalama çıkarma, kosinüs benzerliği, **MapReduce** kalıbıyla tüm benzerlikler | Slayt 27-29, 41-42 |
| `oneri/modeller.py` | Okur ortalaması (temel), kullanıcı-kullanıcı CF, ürün-ürün CF (k = 30) | Slayt 36-49 |
| `oneri/degerlendirme.py` | RMSE, MAE, eşleştirilmiş hipotez testi, Bonferroni | Slayt 18, 50-51 |
| `testler/` | Dersteki 3 çözümlü örneğin aynen bulunduğunu doğrular | Slayt 52-59 |

**MapReduce ile benzerlik:** Her kitap için, onu puanlamış her okur çifti → çarpım (*map*); aynı çiftin çarpımları toplanır (*reduce*). Ortak kitabı olmayan çiftlere hiç bakılmaz.

### B. Büyük veri (`spark/`, `spark_main.py`)
| Dosya | Ne yapar |
|---|---|
| `spark/oturum.py` | Spark oturumu (`local[*]`: bütün çekirdekler; aynı kod kümede değişmeden çalışır) |
| `spark/temizleme.py` | Şemalı okuma, eksik/hatalı/tekrarlı kayıt ayıklama |
| `spark/analiz.py` | Seyreklik, puan dağılımı, uzun kuyruk, en popüler kitaplar (groupBy/agg = MapReduce) |
| `spark/modeller.py` | Temel modeller ve **ALS** (matris ayrıştırma), hiperparametre seçimi |
| `spark/turler.py` | ALS kitap vektörleri üzerinde **K-Means**, etiketlerle doğrulama |

**ALS (Alternating Least Squares):** Fayda matrisi iki küçük matrisin çarpımı olarak yazılır: R ≈ U·Vᵀ. Her okur ve her kitap 30 sayılık bir vektörle temsil edilir; tahmin, iki vektörün çarpımıdır. Model, puanlardan bu vektörleri öğrenir. Dersteki işbirlikçi filtrelemenin makine öğrenmesi (model tabanlı) hâlidir ve Spark'ta dağıtık çalışır.

## 4. Doğrulama
Kod, ders slaytlarındaki elle çözülmüş örneklerin hepsini aynen bulur (**8/8 test geçti**):

| Ders örneği | Slayttaki sonuç | Kodun sonucu |
|---|---|---|
| Kullanıcı-kullanıcı, C kullanıcısının puanı (slayt 57) | 3,27 | 3,27 ✓ |
| Ürün-ürün alıştırması, A ürünü → Kullanıcı 4 (slayt 58-59) | 4,18 | 4,18 ✓ |
| Ürün-ürün örneği, 1. ürün → Kullanıcı 5 (slayt 52-56) | sim = 0,41 / 0,59; tahmin ≈ 2,6 | aynı ✓ |

## 5. Sonuçlar

### A. Dersteki yöntemler (2.000 okurluk örneklem, 44.440 test puanı)
| Model | RMSE ↓ | MAE ↓ |
|---|---|---|
| Okur ortalaması (temel) | 0,895 | 0,701 |
| Kullanıcı-kullanıcı CF | 0,883 | 0,677 |
| **Ürün-ürün CF** | **0,858** | **0,652** |

**Hipotez testi** (3 karşılaştırma, Bonferroni eşiği 0,05 / 3 = 0,0167), üçü de anlamlı:
- Ürün-ürün vs kullanıcı-kullanıcı: t = −11,00, p ≈ 4·10⁻²⁸ → **ürün-ürün daha iyi; dersteki iddia doğrulandı**
- Ürün-ürün vs temel: t = −22,10, p ≈ 4·10⁻¹⁰⁸
- Kullanıcı-kullanıcı vs temel: t = −5,38, p ≈ 8·10⁻⁸

### B. 6 milyon puanın tamamı (PySpark, 1.196.687 test puanı)
| Model | RMSE ↓ | MAE ↓ |
|---|---|---|
| Genel ortalama | 0,990 | 0,774 |
| Okur ortalaması | 0,893 | 0,701 |
| Okur + kitap sapması | 0,856 | 0,667 |
| **ALS (rank = 30, reg = 0,1)** | **0,815** | **0,648** |

- ALS ayarları, eğitim verisinin %10'u ayrılarak seçildi (4 deneme); test verisi seçimde hiç kullanılmadı.
- ALS, okur ortalamasından **%9**, genel ortalamadan **%18** daha az hata yapıyor.
- **Veri büyüdükçe model iyileşiyor:** aynı 2.000 okurluk örneklemde ALS'nin hatası 0,890 (ürün-ürün CF'den kötü). Bütün veriyle eğitilince 0,815'e iniyor ve en iyi model oluyor. Makine öğrenmesi modelleri, büyük veriden en çok fayda gören modellerdir.

### C. Makine öğrenmesiyle türler (K-Means, k = 8)
ALS'nin kitap vektörleri yalnız puanlardan öğrenilir; model kitabın türünü hiç görmez. Bu vektörler K-Means ile 8 gruba ayrıldı, sonra Goodreads etiketleriyle kontrol edildi:

| Küme | Ayırt edici etiketler | Örnek kitaplar |
|---|---|---|
| 1.896 kitap | fantasy | The Hobbit, The Fellowship of the Ring |
| 1.235 kitap | thriller, suspense, mystery | Millennium serisi (Stieg Larsson) |
| 1.304 kitap | literature, classic | The Great Gatsby, 1984, The Catcher in the Rye |
| 1.037 kitap | young-adult, adventure | The Hunger Games, Harry Potter |
| 1.665 kitap | children's books | The Lion, the Witch and the Wardrobe |
| 984 kitap | paranormal romance | Divergent, Mockingjay |
| 723 kitap | new-adult, romance | Twilight serisi |
| 1.156 kitap | chick-lit, contemporary | The Da Vinci Code, The Help |

**Saflık** (bir kümedeki en kalabalık türün payı): model **%29,0**, rastgele kümeler %14,5. Model, türleri hiç bilmeden **rastgeleden 2 kat daha tutarlı** gruplar buldu.

Tüm Spark bölümü 10 çekirdekli bir dizüstünde **3,1 dakikada** çalışır. Tam çıktılar: `sonuclar.txt` (A), `spark_sonuclar.txt` (B, C).

## 6. Tartışma
- **Ürün-ürün neden kazandı?** Dersteki gerekçe bu veride de geçerli: okurların zevki çeşitlidir (aynı kişi polisiye de çocuk kitabı da okur), bir kitap ise genelde tek türdedir. "Bu kitaba benzeyen kitaplar" daha temiz bir sinyaldir.
- **Neden PySpark?** 534 milyon hücrelik matrisi düz Python'la işlemek için örneklem almak gerekti. Spark aynı işi bütün veriyle, bütün çekirdekleri kullanarak dakikalar içinde yapıyor ve aynı kod gerçek bir kümede (Hadoop/YARN) değişmeden çalışır.
- **Sınırlılıklar:** Kümelerin siluet skoru düşük (0,07): türler kesin sınırlarla ayrılmıyor, birbirine karışıyor (bir kitap hem "young-adult" hem "fantasy" olabilir). Bazı kümelerde beklenmedik kitaplar var (örneğin fantasy kümesinde *Gone Girl*). Kitapların yarısı az puanlandığı için (uzun kuyruk), ilk bölümde öneri listesi en az 50 kişinin puanladığı kitaplarla sınırlandı.

## 7. Çalıştırma
```bash
# A. Sıfırdan algoritma: Python 3, ek kütüphane yok (~30 sn)
python3 main.py
python3 -m unittest discover testler -v

# B. Büyük veri: Python 3.12 + PySpark + Java 17/21 (~3 dk)
pip install -r requirements.txt
python spark_main.py
```
Veri `veri/goodbooks/` klasöründe olmalıdır: https://github.com/zygmuntz/goodbooks-10k adresinden `ratings.csv`, `books.csv`, `book_tags.csv`, `tags.csv`.
