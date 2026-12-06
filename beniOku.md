.# Raspberry Pi 4B Üzerinde Hafif 1D-CNN Tabanlı IoT Saldırı Tespit Sistemi (IDS)

**Ağ ve Bilgi Güvenliği Proje Teslimi** · Ömer Yıldırım (`254410108`) · Kastamonu Üniversitesi, Bilgisayar Mühendisliği  
**Ders Sorumlusu:** Ahmet Nusret Özalp

> **Amaç:** Sınırlı işlem ve bellek kaynaklarına sahip uç cihazlarda (Raspberry Pi 4 Model B profili) ağ trafiğini gerçek zamanlı analiz ederek 34 farklı ağ trafiği sınıfını (33 saldırı türü ve temiz trafik) tespit etmek; sınıflandırma başarısının yanında çıkarım gecikmesi, bellek ayak izi, model boyutu ve enerji tüketimini ölçmek.

Bu depo üç ana bileşenden oluşur:

1. **Oransal Veri Hazırlama (`veri_hazirla.py`):** 9,43 GB boyutundaki ham CIC-IoT2023 arşivini (`45.018.243` geçerli akış) bellek taşması olmadan akış (streaming) yöntemiyle tarar; Hamilton en büyük kalan yöntemi ve genelleştirilmiş Knuth Algoritması S ile doğal sınıf dağılımını bire bir koruyan `100.000` örneklik ayrık test (`test_100k_oransal.csv`) ve doğrulama kümeleri üretir.
2. **Hafif 1D-CNN Modeli ve TFLite Dönüşümü (`model_egit.py`):** 39 ağ akışı özniteliğini sızıntısız Z-score ve seçici logaritmik dönüşümlerle işler; yalnızca `77.938` parametreli derinlik-ayrılabilir 1D-CNN mimarisini eğitir ve `FP32`, `FP16`, `INT8` TensorFlow Lite modellerine dönüştürür.
3. **Canlı Raspberry Pi 4B Benzetim ve İzleme Motoru (`app.py`, `index.html`, `docker-compose.yml`):** Docker üzerinde `4 CPU` ve `2048 MB RAM` ile sınırlandırılmış sanal Raspberry Pi 4B profilinde `ai-edge-litert` motoru ile canlı paket akışı çalıştırır; `O(1)` gecikme histogramı, `34×34` artımlı karışıklık matrisi ve CPU tabanlı Pi 4B güç modeli üzerinden anlık metrik üretir.

📄 **Ayrıntılı Proje Raporu:** `Raspberry_Pi_4B_IoT_IDS_Tez_Raporu.docx`

---

## Hızlı Başlangıç

Python 3.12+ veya Docker ortamı yeterlidir. Depoda hazır eğitilmiş TFLite modelleri (`models/`) ve `100.000` örneklik oransal test kümesi (`test_100k_oransal.csv`) yer aldığı için doğrudan canlı test başlatılabilir.

```bash
git clone https://github.com/omryild55/Raspberry_Pi_IoT_IDS.git
cd Raspberry_Pi_IoT_IDS

# 1. Seçenek: Docker ile Sanal Raspberry Pi 4B (4 CPU / 2048 MB RAM) ortamında başlatma
docker-compose up --build

# 2. Seçenek: Yerel Python ortamında doğrudan çalıştırma
pip install -r requirements.txt
python app.py
# Windows için tek tıkla başlatma: IDS_Baslat.bat
```

Uygulama ayağa kalktığında web arayüzüne tarayıcı üzerinden erişilebilir:
* **Canlı İzleme Paneli:** `http://localhost:8002`

İsteğe bağlı olarak ham veri setinden kümeleri yeniden üretmek veya modeli sıfırdan eğitmek için:

```bash
python veri_hazirla.py    # Ham CIC-IoT2023 arşivinden ayrık eğitim/doğrulama/100K test üretir
python model_egit.py      # 1D-CNN modelini eğitir ve FP32 / FP16 / INT8 TFLite dışa aktarır
```

---

## Deneysel Sonuçlar (`test_100k_oransal.csv`)

### 1. İkili ve 34 Sınıflı Sınıflandırma Performansı (TFLite FP32)

| Değerlendirme Düzeyi | Metrik | Sonuç | Açıklama |
| :--- | :--- | :---: | :--- |
| **İkili (Saldırı vs BENIGN)** | Doğruluk (Binary Accuracy) | **%99,15** | `99.150 / 100.000` doğru ikili karar |
| **İkili (Saldırı vs BENIGN)** | Kesinlik (Binary Precision) | **%99,72** | `TP = 97.083`, `FP = 268` |
| **İkili (Saldırı vs BENIGN)** | Duyarlılık (Binary Recall) | **%99,40** | `TP = 97.083`, `FN = 582` (kaçırma `%0,60`) |
| **İkili (Saldırı vs BENIGN)** | İkili F1-Skoru | **%99,56** | Yüksek saldırı yakalama dengesi |
| **Çok Sınıflı (34 Sınıf)** | Genel Doğruluk (Accuracy) | **%78,20** | Hataların `%96,10`'u saldırı alt türü karışıklığı |
| **Çok Sınıflı (34 Sınıf)** | Ağırlıklı / Makro F1 | **%76,90 / %59,56** | Nadir L7 sınıfları dahil 34 sınıf ortalaması |

### 2. Model Kuantizasyon Karşılaştırması

| Model Varyantı | Boyut (KB) | Sıkıştırma | 34-Sınıf Doğruluk | Makro F1 | İkili Recall | Ort. Gecikme (ms) | Enerji (µJ/pkt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Keras FP32 (Kaynak)** | 1.010,63 | 1,00× | — | — | — | — | — |
| **TFLite FP32** | 313,39 | 3,22× | %78,19 | %59,56 | %99,40 | 0,1105 | 541,81 |
| **TFLite FP16** | 167,38 | 6,04× | %78,20 | %59,55 | %99,40 | 0,1338 | 648,22 |
| **TFLite INT8 (Dinamik)** | **95,07** | **10,63×** | %78,12 | %59,43 | **%99,41** | **0,0797** | **429,25** |

### 3. Sanal Raspberry Pi 4B Canlı Akış Ölçümleri (`4 CPU / 2048 MB RAM`)

```text
[+] 100.000 paketlik oransal test akışı tamamlandı (Süre: 4,13 sn | Hız: 24.233 paket/sn)
    Model Çıkarım Gecikmesi  -> Ort: 0,0175 ms | P50: 0,0143 ms | P95: 0,0271 ms | P99: 0,0926 ms
    Uçtan Uca (E2E) Gecikme  -> Ort: 0,0249 ms | P95: 0,0397 ms
    Kaynak Kullanımı         -> Ort. CPU: %9,73 | Süreç RAM: 127,4 MB (~%6,2 limit)
    Tahmini Güç ve Enerji    -> Ort. Güç: 3,06 W | Toplam: 12,803 J | Paket Başı: 128,03 µJ
```

---

## Sistem Mimarisi

```text
┌─────────────────────────┐     ┌─────────────────────────┐     ┌─────────────────────────┐
│  1. Veri Hazırlama      │     │  2. Hafif 1D-CNN        │     │  3. TFLite Dönüşüm      │
│  • CIC-IoT2023 (45,02M) │────▶│  • Giriş: (1, 39, 1)    │────▶│  • FP32: 313,39 KB      │
│  • Hamilton + Knuth S   │     │  • Conv1D + SepConv1D   │     │  • FP16: 167,38 KB      │
│  • 100K oransal test    │     │  • 77.938 parametre     │     │  • INT8:  95,07 KB      │
│  • Sızıntısız Z-score   │     │  • 34 sınıf Softmax     │     │  • Saf JSON meta        │
└─────────────────────────┘     └─────────────────────────┘     └────────────┬────────────┘
                                                                             │
┌────────────────────────────────────────────────────────────────────────────▼────────────┐
│  4. Sanal Raspberry Pi 4B Canlı İzleme ve Ölçüm Katmanı (Docker: 4 CPU / 2048 MB RAM)   │
│  • ai-edge-litert (4 thread)  • 34×34 artımlı matris  • 951 aralıklı O(1) histogram     │
│  • CPU tabanlı Pi 4B güç/enerji modeli (2,7–6,4 W)    • FastAPI + Canlı Web Paneli      │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Dizin Yapısı

```text
Raspberry_Pi_IoT_IDS/
├── app.py                                    # FastAPI sunucusu, TFLite çıkarım ve canlı ölçüm motoru
├── index.html                                # Canlı izleme, gecikme dağılımı ve kıyaslama arayüzü
├── veri_hazirla.py                           # Hamilton + Knuth Alg. S ile sızıntısız veri ayrıştırma
├── model_egit.py                             # 1D-CNN eğitimi ve FP32/FP16/INT8 TFLite dönüştürücü
├── models/                                   # Eğitilmiş Keras/TFLite modelleri ve model_meta.json
├── test_100k_oransal.csv                     # Doğal sınıf oranlarını koruyan 100.000 örneklik test kümesi
├── Dockerfile                                # Sanal Raspberry Pi 4B konteyner tanımı
├── docker-compose.yml                        # 4 CPU ve 2048 MB RAM kaynak kısıtlı servis yapılandırması
├── requirements.txt                          # Python bağımlılıkları
├── IDS_Baslat.bat                            # Windows tek tıkla başlatma betiği
└── Raspberry_Pi_4B_IoT_IDS_Tez_Raporu.docx   # Kapsamlı proje teslim raporu
```

---

## Notlar ve Kısıtlar

* **Veri Seti Boyutu:** 9,43 GB boyutundaki ham `DEV_Veri_Seti.csv` arşivi GitHub dosya boyutu sınırları nedeniyle depoya dahil edilmemiştir; tüm test ve canlı akış doğrulamaları doğrudan depodaki `test_100k_oransal.csv` üzerinden çalıştırılabilir.
* **Güç ve Sıcaklık Ölçümü:** Güç ve enerji değerleri Raspberry Pi 4B'nin CPU yüküne dayalı referans güç eğrisinden ($P = 2,7 + (\text{CPU}\% / 100) \times 3,7\text{ W}$) hesaplanmaktadır.