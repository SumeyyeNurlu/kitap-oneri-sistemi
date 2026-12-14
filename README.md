# goodbooks-10k ile Kitap Öneri Sistemi

**Big Data (Büyük Veriye Giriş) · Dönem Projesi** · Sümeyye Nurlu · G231210053

## 1. Amaç
Derste işlenen öneri sistemleri yöntemlerini (Ders 11, *Recommender Systems Part 1*) gerçek ve büyük bir veri setinde uygulamak:
1. Kullanıcıların okumadığı kitaplara kaç puan vereceklerini tahmin etmek,
2. Kullanıcı-kullanıcı ve ürün-ürün işbirlikçi filtrelemeyi karşılaştırmak,
3. Dersteki *"ürün-ürün genelde daha iyi çalışır"* (slayt 50-51) iddiasını hipotez testiyle sınamak.

## 2. Veri
**goodbooks-10k** (Goodreads sitesinden derlenmiş, Zygmunt Zając, https://github.com/zygmuntz/goodbooks-10k): **53.424 kullanıcının 10.000 kitaba verdiği 5.976.479 puan** (1-5 yıldız).

Fayda matrisinin yalnızca **%1,12'si dolu, %98,88'i boş**. Bu, dersteki "Why Big Data?" (slayt 8) sorusunun somut karşılığıdır: matris çok büyük ve çok seyrektir.

**Örnekleme:** 6 milyon puanın hepsiyle bütün kullanıcı çiftlerinin benzerliğini tek bir dizüstü bilgisayarda düz Python ile hesaplamak çok uzun sürer. Bu yüzden **rastgele 2.000 kullanıcı** seçildi (sabit tohum = 42): 9.957 kitap, **222.204 puan**. Örneklemin boşluk oranı (%98,88) bütün veriyle aynıdır, yani örneklem verinin yapısını korur.

Değerlendirme için puanlar rastgele **%80 eğitim / %20 test** olarak ayrıldı (177.764 / 44.440 puan). Test puanları modele gösterilmez.

## 3. Yöntem ve ders atıfları
"Slayt N" = `11-Recommender_System_Part1_with_Example-v2.pdf` dosyasının N. sayfası.

| Dosya | Ne yapar | Ders |
|---|---|---|
| `oneri/veri.py` | Veriyi okur, örneklem alır, fayda matrisine çevirir, eğitim/test böler | Slayt 8, 15-18 |
| `oneri/benzerlik.py` | Ortalama çıkarma, kosinüs benzerliği, tüm benzerlikleri **MapReduce** kalıbıyla hesaplama | Slayt 27-29, 41-42; Data Frameworks: MapReduce |
| `oneri/modeller.py` | 3 model: kullanıcı ortalaması (temel), kullanıcı-kullanıcı CF, ürün-ürün CF | Slayt 36-49 |
| `oneri/degerlendirme.py` | RMSE, MAE, eşleştirilmiş hipotez testi, Bonferroni düzeltmesi | Slayt 18, 50-51; Large Scale Hypothesis Testing |
| `testler/test_ders_ornekleri.py` | Dersteki 3 çözümlü örneğin aynen bulunduğunu doğrular | Slayt 52-59 |
| `main.py` | Bütün adımları sırayla çalıştırır | — |

**Algoritma (slayt 39-45):**
0. Her kullanıcının puanından kendi ortalamasını çıkar, boşları 0 say.
1. Kosinüs benzerliğiyle, kitabı puanlamış en benzer **k = 30** komşuyu bul (slayt 42).
2. Komşuların puanlarının benzerlikle ağırlıklı ortalamasını al (slayt 44).

Ürün-ürün için aynı yöntem matris çevrilerek uygulanır (slayt 46: *"flip rows/columns"*).

**MapReduce ile benzerlik:** Her kitap için, o kitabı puanlamış her kullanıcı çifti (a, b) → çarpım yayılır (*map*). Aynı çiftin çarpımları toplanır (*reduce*). Hiç ortak kitabı olmayan çiftlere hiç bakılmaz. Seyrek veride hesabı hızlandıran budur.

## 4. Doğrulama
Kod, ders slaytlarındaki elle çözülmüş örneklerin hepsini aynen bulur (8/8 test geçti):

| Ders örneği | Slayttaki sonuç | Kodun sonucu |
|---|---|---|
| Kullanıcı-kullanıcı, C → Fargo (slayt 57) | 3,27 | 3,27 ✓ |
| Ürün-ürün alıştırması, Film A → Kullanıcı 4 (slayt 58-59) | 4,18 | 4,18 ✓ |
| Ürün-ürün örneği, Film 1 → Kullanıcı 5 (slayt 52-56) | sim = 0,41 / 0,59; tahmin ≈ 2,6 | aynı ✓ |

## 5. Sonuçlar (44.440 test puanı)

| Model | RMSE ↓ | MAE ↓ |
|---|---|---|
| Kullanıcı ortalaması (temel) | 0,895 | 0,701 |
| Kullanıcı-kullanıcı CF | 0,883 | 0,677 |
| **Ürün-ürün CF** | **0,858** | **0,652** |

- **MAE 0,65:** ürün-ürün modeli bir kitaba vereceğin puanı ortalama **0,65 yıldız** farkla tahmin ediyor.
- Ürün-ürün, temel modelden RMSE'de %4, MAE'de %7 daha az hata yapıyor.
- **Hipotez testi:** 3 karşılaştırma yapıldığı için Bonferroni eşiği 0,05 / 3 = 0,0167. Üç farkın üçü de anlamlı:
  - Ürün-ürün vs kullanıcı-kullanıcı: t = −11,00, p ≈ 4·10⁻²⁸ → **ürün-ürün daha iyi**
  - Ürün-ürün vs temel: t = −22,10, p ≈ 4·10⁻¹⁰⁸ → ürün-ürün daha iyi
  - Kullanıcı-kullanıcı vs temel: t = −5,38, p ≈ 8·10⁻⁸ → kullanıcı-kullanıcı daha iyi

Tüm program yaklaşık 30 saniyede çalışır. Tam çıktı `sonuclar.txt` dosyasında.

## 6. Tartışma
Derste ürün-ürün yönteminin "**genelde**" (*often*) daha iyi olduğu söylenir (slayt 50-51), çünkü *"items are simpler, users have multiple tastes"*. **Bu veri setinde iddia doğrulandı.** Olası nedenler:
- Okurların zevki çeşitli: aynı kişi hem polisiye hem çocuk kitabı hem klasik okuyabilir. Bu yüzden iki kullanıcının benzerliği karışık bir sinyaldir.
- Kitaplar ise genelde tek türe aittir. "Bu kitabı sevenler şunu da sevdi" sinyali daha temizdir.
- Kullanıcı-kullanıcı modeli temel modeli ancak az farkla geçebildi. Okurların zevki çeşitlendikçe "bana benzeyen kişi" bulmak zorlaşıyor.

**Sınırlılıklar:** Kitapların yarısı örneklemde 10'dan az kişi tarafından puanlanmış (uzun kuyruk, slayt 11-14). Bu kitapların tahmini tek bir benzer kitaba dayanabildiği için öneri listesinde yalnız **en az 50 kişinin puanladığı** kitaplar önerilir. Proje tek bilgisayarda düz Python ile 2.000 kişilik örneklemle çalışır. Bütün veri (53 bin kişi) için aynı map-reduce mantığı Spark/Hadoop'ta dağıtık çalıştırılır.

## 7. Çalıştırma
Python 3 yeterlidir, ek kütüphane gerekmez.
```bash
python3 main.py                              # tüm proje (~30 sn)
python3 -m unittest discover testler -v      # ders örnekleriyle doğrulama
python3 main.py --n 1000 --k 50              # farklı ayarlar
```
Veri `veri/goodbooks/` klasöründe olmalıdır: https://github.com/zygmuntz/goodbooks-10k adresinden `ratings.csv` ve `books.csv`.
