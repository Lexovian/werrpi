# WERR-Pi / WERR-Log6 (Türkçe)

**Tek Bir Tüketici Laptopunda 6 Trilyonuncu Bitte 6 Temel Doğal Logaritmanın (ve 400 Milyarıncı Bitte $\pi$'nin) Ortak Tabanlı 128-Bit Sabit Noktalı GPU Çıkarımı**

[![CI & Sıfır-Güven Denetimi](https://github.com/Lexovian/werrpi/actions/workflows/ci.yml/badge.svg)](https://github.com/Lexovian/werrpi/actions/workflows/ci.yml)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24655507.svg)](https://doi.org/10.5281/zenodo.24655507)
[![Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.24655506-0077B5.svg)](https://doi.org/10.5281/zenodo.24655506)
[![Lisans: BSL-1.1 | ITouch Systems](https://img.shields.io/badge/Lisans-BSL--1.1%20%7C%20ITouch%20Systems-0A66C2.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CUDA PTX sm_89](https://img.shields.io/badge/CUDA-PTX%20128--bit%20Sabit--Nokta-76B900.svg)](werrpi/log6_cuda.py)
[![SHA-256 Manifest](https://img.shields.io/badge/SHA--256%20Manifest-10%2F10%20M%C3%BCh%C3%BCrl%C3%BC-2EA043.svg)](benchmarks/WERRPI_SEAL_MANIFEST.json)

**Dil:** [English (README.md)](README.md) · **Türkçe**

> **Bilimsel Kapsam Notu:** `WERR-Pi` / `WERR-Log6`, $O(1)$ bellekle **izole BBP-tipi / Bellard onaltılık basamak çıkarımı** yapar — önceki basamakları hesaplamadan veya saklamadan doğrudan hedef bit derinliğine (örneğin 6 trilyonuncu bit $\approx 1{,}806$ trilyon ondalık basamak derinliği) atlayarak doğrulanmış 20–21 onaltılık basamaklık (80–84 bit) pencereyi çıkarır. Sıralı tüm basamakları basan Chudnovsky genişletmesi değil, sıfır-bellekli izole basamak çıkarım motorudur.

---

## 1. Mühürlü Rekor Sonuçları (Tek Laptop: RTX 4060 Laptop GPU, ~82 W)

### A. WERR-Log6 — 6 Trilyonuncu Bitte 6 Temel Logaritma (`hex_pos = 1.500.000.000.000`)

4-tabanlı cebirsel ayrıştırma ($A, B, C, D$) ve 3 birleştirilmiş 64-bit Montgomery + Möller–Granlund 128-bit sabit noktalı CUDA PTX çekirdeği (`A_odd`, `F_D`, `B&C`) ile tek bir taramada **6 temel doğal logaritma eşzamanlı** çıkarılır (**`2,104 milyar modexp/sn`**, `39,6 dk` birincil + `40,5 dk` bağımsız `shifted+1` doğrulama = toplam `80,1 dk`, `0,109 kWh` GPU enerjisi):

| Sabit | Cebirsel Taban | Doğrulanmış Hex Penceresi (`hex_pos = 1.5×10¹²`) | Doğrulanmış Kesinlik |
| :--- | :--- | :--- | :--- |
| $\ln(2)$ | $2A + B$ | `DE88285F7D8234FF4CF79` | **21 hex (84 bit)** |
| $\ln(3)$ | $3A + 2B$ | `7DEE7C6BAD525E1C7B74` | **20 hex (80 bit)** |
| $\ln(5)$ | $5A + 2B - D$ | `CB1CE342860B2340DFF32` | **21 hex (84 bit)** |
| $\ln(6)$ | $5A + 3B$ | `5C76A4CB2AD4931BC86C8` | **21 hex (84 bit)** |
| $\ln(7)$ | $6A + 3B - C$ | `88A93D54744EB2500001` | **20 hex (80 bit)** |
| $\ln(10)$ | $7A + 3B - D$ | `A9A50BA2038D58402CEA` | **20 hex (80 bit)** |

### B. WERR-Pi — 400 Milyarıncı Bitte $\pi$ (`hex_pos = 100.000.000.000`)

128-bit sabit noktalı Bellard formülü ile (**`2,370 milyar modexp/sn`**, `118,1 sn` birincil + `118,4 sn` `shifted+1` doğrulama, ortalama `85,5 W`):
- **Doğrulanmış Hex (`hex_pos = 10¹¹`):** `9C381872D27596F81D0E48B95A6` (**27 hex / 108 bit**, 26 basamak `shifted+1` örtüşmesi)

---

## 2. Sıfır-Güven Bağımsız Doğrulama (GPU Gerektirmeden `< 1 sn`)

Mühürlü 6 trilyonuncu bit kayıtlarını doğrulamak için NVIDIA GPU'ya ihtiyacınız **yoktur**:

```bash
# 1. Birim testleri (Bellard, BBP, Verifier, Bağımsız Orchestrator)
python -m unittest discover -s tests -v

# 2. 4 Katmanlı CPU Sıfır-Güven Denetimi:
#    - Kesin Q-rasyonel taban özdeşlik ispatı (fractions.Fraction)
#    - 203+203 parçalı JSONL kesintisiz bölümleme ve sıfırdan yeniden toplama (pos0 & pos1)
#    - Modulo-1 doğrusal kombinasyon tutarlılığı (ln 2 + ln 3 == ln 6, ln 2 + ln 5 == ln 10) + shifted+1 örtüşmesi
#    - 10 mühürlü dosyanın tamamında kriptografik SHA-256 doğrulaması
python scripts/ci_verify_cpu.py
```

NVIDIA CUDA GPU bulunan makinelerde 5 katmanlı tam denetim (6 trilyon ölçeğinde saf Python `pow()` vs GPU çekirdeği 128/128 bit kıyaslaması dahil):

```bash
python scripts/independent_audit_6tbit.py
```

---

## 3. Yazarlar, Kurumsal Koruma & Lisans

### Yazarlar
* **Dağhan Dağlı¹** — ¹Toros Science High School, MEV (Toros University), Mersin, Türkiye · ORCID: [0009-0003-2492-8313](https://orcid.org/0009-0003-2492-8313) · [@Lexovian](https://github.com/Lexovian)
* **Volkan Dağlı²,³,\*** *(Sorumlu yazar)* — ²Anadolu University, Eskişehir, Türkiye · ³ITouch Systems, Çukurova University Technopark, Adana, Türkiye · ORCID: [0009-0000-1587-8703](https://orcid.org/0009-0000-1587-8703) · [@pCwOrM](https://github.com/pCwOrM)
* **Zerrin Dağlı⁴,⁵** — ⁴Mersin University, Mersin, Türkiye · ⁵Yusuf Kalkavan Anatolian High School, Ministry of National Education, Mersin, Türkiye · ORCID: [0000-0001-9490-6425](https://orcid.org/0000-0001-9490-6425)

**Teşekkür:** **ITouch Systems** ve **Bekirhan Dağlı**'ya (ITouch Systems ortağı) destekleri için teşekkür ederiz.

### Lisans & ITouch Bilişim Sistemleri Kurumsal Koruması
Bu depo, **ITOUCH BİLİŞİM SİSTEMLERİ MÜHENDİSLİK DANIŞMANLIK SANAYİ VE TİCARET LİMİTED ŞİRKETİ** (Çukurova Üniversitesi Teknokent, Adana, Türkiye) kurumsal koruması altında **Business Source License 1.1 (`BSL-1.1`)** ile lisanslanmıştır:
- **Akademik, Eğitim ve Ticari Olmayan Araştırma Kullanımı:** Bilimsel doğrulama, fork, benchmark, atıf ve açık erişim arşivleme için **%100 ücretsizdir**.
- **Ticari / Üretim Kullanımı:** ITouch Bilişim Sistemleri Ltd. Şti.'den yazılı ticari lisans gerektirir (`info@itouch.com.tr`).
- **Dönüşüm Tarihi & Lisansı:** **`2030-01-01`** tarihinde otomatik olarak **Apache License 2.0**'a dönüşür.
- Ayrıntılar için [`LICENSE`](LICENSE) ve [`NOTICE`](NOTICE) dosyalarına bakınız.

Detaylı Türkçe mühendislik raporu: [`docs/WERRPI_MASTER_REPORT_TR.md`](docs/WERRPI_MASTER_REPORT_TR.md) · Mühürlü sertifika: [`docs/WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md`](docs/WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md)

**Akademik Preprint & Çalışma Kağıtları:**
* **Kanonik Preprint (Zenodo: [`10.5281/zenodo.24655507`](https://zenodo.org/records/24655507) · Concept DOI: [`10.5281/zenodo.24655506`](https://doi.org/10.5281/zenodo.24655506) · arXiv `cs.MS`, `cs.DC` — 7 sayfa, 4 vektörel figür):** [`paper/WERR_Log6_6Tbit_Preprint_v1.0.1.pdf`](paper/WERR_Log6_6Tbit_Preprint_v1.0.1.pdf)
* **SSRN Working Paper Sürümü (CompSciRN / EngRN / Hesaplama Ekonomisi — 5 sayfa):** [`paper/WERR_Log6_6Tbit_SSRN_Working_Paper_v1.0.1.pdf`](paper/WERR_Log6_6Tbit_SSRN_Working_Paper_v1.0.1.pdf)
