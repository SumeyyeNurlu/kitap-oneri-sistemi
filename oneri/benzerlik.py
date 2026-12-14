"""Benzerlik hesapları.

Ders atıfları:
- Slayt 27-29: "Distance Metrics (for Similarity)". Kosinüs benzerliği
  X·Y / (||X|| ||Y||) olarak tanımlanır.
- Slayt 41-42: "Update u: mean center, missing to 0". Her satırdan kendi
  ortalaması çıkarılır, eksik değerler 0 sayılır.
- Slayt 1 (dersin genel haritası), "Data Frameworks: MapReduce":
  tüm benzerlikler map → shuffle → reduce kalıbıyla hesaplanır.

Veri biçimi: {satır_id: {sütun_id: puan}}. Boş hücreler hiç yazılmaz
(seyrek matris). Kullanıcı-kullanıcı için satır = kullanıcı; ürün-ürün için
matris çevrilir (satır = ürün), bkz. slayt 46.
"""
from collections import defaultdict
from math import sqrt


def ortalamalar(satirlar):
    """Her satırın, dolu hücrelerinin ortalaması."""
    return {s: sum(v.values()) / len(v) for s, v in satirlar.items() if v}


def merkezle(satirlar):
    """Slayt 41-42: ortalamayı çıkar. Eksikler yazılmadığı için zaten 0 sayılır."""
    ort = ortalamalar(satirlar)
    return {s: {k: p - ort[s] for k, p in v.items()} for s, v in satirlar.items() if v}


def cevir(satirlar):
    """Matrisi çevirir (satır ↔ sütun). Slayt 46: "Flip rows/columns of utility matrix"."""
    sonuc = defaultdict(dict)
    for s, v in satirlar.items():
        for k, p in v.items():
            sonuc[k][s] = p
    return dict(sonuc)


def kosinus(x, y):
    """İki seyrek vektörün kosinüs benzerliği (slayt 29)."""
    if len(x) > len(y):
        x, y = y, x
    carpim = sum(a * y[k] for k, a in x.items() if k in y)
    nx = sqrt(sum(a * a for a in x.values()))
    ny = sqrt(sum(b * b for b in y.values()))
    return carpim / (nx * ny) if nx and ny else 0.0


def tum_benzerlikler(satirlar):
    """Bütün satır çiftlerinin merkezlenmiş kosinüs benzerliği, MapReduce kalıbıyla.

    MAP     : her sütun için, o sütunda değeri olan her satır çifti (a, b)
              için (a, b) → a_değer × b_değer yayılır.
    SHUFFLE : aynı (a, b) anahtarları bir araya toplanır.
    REDUCE  : bir anahtarın değerleri toplanır. Sonuç, a ile b'nin nokta çarpımıdır.
    Son adımda nokta çarpım iki normun çarpımına bölünür, yani kosinüs elde edilir.

    Hiç ortak sütunu olmayan çiftler hiç üretilmez. Seyrek büyük veride
    işi hızlandıran da budur: n² çiftin hepsine bakılmaz.

    Döndürür: {a: {b: benzerlik}} (simetrik).
    """
    merkez = merkezle(satirlar)
    norm = {s: sqrt(sum(d * d for d in v.values())) for s, v in merkez.items()}

    # MAP girdisi: sütun → [(satır, merkezlenmiş değer), ...]
    sutunlar = defaultdict(list)
    for s, v in merkez.items():
        for k, d in v.items():
            if d != 0:
                sutunlar[k].append((s, d))

    # MAP + SHUFFLE + REDUCE: (a, b) anahtarına gelen çarpımlar toplanır
    nokta = defaultdict(lambda: defaultdict(float))
    for liste in sutunlar.values():
        for i, (a, da) in enumerate(liste):
            for b, db in liste[i + 1:]:
                if a < b:
                    nokta[a][b] += da * db
                else:
                    nokta[b][a] += da * db

    benz = defaultdict(dict)
    for a, komsular in nokta.items():
        for b, t in komsular.items():
            s = t / (norm[a] * norm[b])
            benz[a][b] = s
            benz[b][a] = s
    return dict(benz)
