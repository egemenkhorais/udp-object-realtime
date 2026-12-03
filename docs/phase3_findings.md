# Faz 3 Bulguları: UDP Grid-Tile İletimi ve Paket Kaybı Altında MOT Baseline

## Deney Kurulumu
- **Taşıma Katmanı:** 8×8 grid-tile UDP paketleme (`JPEG quality=75`, `resize_width=960`, `target_fps=30`)
- **Kanal Kayıp Modeli:** Gilbert-Elliott patlamalı kayıp (`burst_length=4.0`, hedef kayıp: `%0, %5, %10, %20`)
- **Kayıp Gizleme (Baseline):** `zero` (siyah dolgu) vs. `prev` (önceki kareden blok kopyalama)
- **Tespit & Takip:** VisDrone eğitilmiş YOLO11n (`best.pt`, `imgsz=960`) + optimize ByteTrack

## Sayısal Karşılaştırma Tablosu

| Sekans | Kayıp Modu | Hedef | Gizleme | Ort. Tile Kaybı | FPS | Det/F | Unique IDs | AvgLife (kare) | MaxPkt |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `uav0000086` | `none` | 0% | `zero` | 0.1% | 20.7 | 37.87 | 170 | 103.3 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 5% | `zero` | 5.2% | 21.3 | 35.61 | 161 | 102.6 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 5% | `prev` | 5.2% | 21.5 | 37.80 | 168 | 104.4 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 10% | `zero` | 10.0% | 25.4 | 33.23 | 157 | 98.2 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 10% | `prev` | 10.0% | 25.1 | 37.83 | 173 | 101.5 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 20% | `zero` | 19.8% | 25.2 | 28.46 | 164 | 80.5 | 2078 B |
| `uav0000086` | `gilbert_elliott` | 20% | `prev` | 19.8% | 25.4 | 37.58 | 181 | 96.3 | 2078 B |
| `uav0000117` | `none` | 0% | `zero` | 0.0% | 14.9 | 32.12 | 300 | 37.4 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 5% | `zero` | 5.2% | 17.1 | 29.78 | 303 | 34.3 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 5% | `prev` | 5.2% | 17.0 | 32.42 | 315 | 35.9 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 10% | `zero` | 9.8% | 16.8 | 27.49 | 295 | 32.5 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 10% | `prev` | 9.8% | 16.6 | 32.40 | 319 | 35.4 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 20% | `zero` | 19.6% | 17.1 | 22.46 | 318 | 24.6 | 2065 B |
| `uav0000117` | `gilbert_elliott` | 20% | `prev` | 19.6% | 17.2 | 32.09 | 360 | 31.1 | 2065 B |

## Temel Bulgular ve Faz 4 Gerekçesi
1. **Ham kayıp (`zero`) tespiti ve takibi sert düşürüyor:** `%20` kayıpta `uav0000086` sekansında `Det/F` `37.87 → 28.46` (`-24.8%`), `uav0000117` sekansında `32.12 → 22.46` (`-30.1%`) ve `AvgLife` `37.4 → 24.6` (`-34.2%`) seviyesine geriledi.
2. **Zamansal kopya (`prev`) hızlı kamera hareketinde hayalet tespit (*ghosting*) ve ID parçalanması üretiyor:** `uav0000117` sekansında `%5` ve `%10` kayıpta `prev` tespit sayısı (`32.42` ve `32.40`) kayıpsız baz değerin (`32.12`) üstüne çıktı; `%20` kayıpta ise benzersiz ID sayısı `300 → 360` (`+20%`) fırlarken ortalama takip ömrü `37.4 → 31.1` (`-16.8%`) kareye düştü.
3. **Ağ/MTU notu:** Gerçek VisDrone dokusuyla 8×8 grid + `JPEG 75` paket boyutu `~2078 B` seviyesine ulaştı. IP parçalanmasını önlemek için gerçek ağ dağıtımında `JPEG quality=60` veya `10×10` grid tercih edilebilir.
4. **Sonraki Adım (Faz 4):** Hızlı kamera hareketindeki hizasız kopya etkisini gidermek için 7-kanallı hafif **Spatio-Temporal U-Net** (`[bozuk_kare_t, önceki_kare_{t-1}, loss_mask_t]`) ve **Loss-Aware YOLO fine-tuning** uygulanacaktır.
