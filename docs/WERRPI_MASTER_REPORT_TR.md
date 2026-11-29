# WERR-Pi v4.1 & WERR-Log6 — Kapsamlı Teknik, Bilimsel ve Rekor Raporu

> **Proje:** WERR-Pi / WERR-Log6 (Zero-VRAM, Zero-FP64, 128-Bit Sabit Noktalı İzole Basamak Çıkarma Motoru)  
> **Temel Çerçeve:** `werr` v0.5.2 (Zero-VRAM Fractal System-1 Karar Motoru)  
> **Tarih (UTC):** `2026-11-28`  
> **Test Sistemi:** Tek bir tüketici dizüstü bilgisayarı — **Intel Core i9-13900HX** (24 çekirdek / 32 iş parçacığı) + **NVIDIA GeForce RTX 4060 Laptop GPU** (`SM 8.9`, Ada Lovelace, 3.072 CUDA çekirdeği, ~80–85 W)  
> **Ana Kriptografik Mühür (`werr_log6_6Tbit_record.json`):** `9b468255e3c82f933d77ee3012e5b9cadefadff71bc6aac03c3ecf2a4e6df0b2`  
> **Birim Test & Bağımsız Denetim Durumu:** `21/21` birim testi GEÇTİ (`0.394 sn`) · `5/5` sıfır-güven bağımsız denetim katmanı GEÇTİ (`0 hata`, 9/9 dilimde `128/128 bit` saf Python eşleşmesi)

---

## 1. Yapılan İşin Anlatımı: Biz Tam Olarak Ne Kurduk ve Ne Başardık?

Bu projede, tek bir dizüstü bilgisayar üzerinde **neredeyse sıfır bellek (`32 KB` VRAM, `0 bayt` geçici disk)** kullanarak, temel matematik sabitlerinin ($\pi$, $\ln 2$, $\ln 3$, $\ln 5$, $\ln 6$, $\ln 7$, $\ln 10$) **yüz milyarlarca ve trilyonlarca basamak ötesindeki** ikili (binary) ve onaltılık (hexadecimal) hanelerine doğrudan atlayabilen, çoklu-backend (CUDA, Rust, C11/OpenMP, Python) yüksek başarımlı bir hesaplama motoru tasarladık, sıfırdan geliştirdik, optimize ettik, gerçek donanım üzerinde koşturduk ve 5 bağımsız denetim katmanıyla doğruladık.

### Geleneksel Yaklaşımdan Farkı Nedir?
Bir matematik sabitinin örneğin 1,8 trilyonuncu ondalık basamağını geleneksel ardışık yöntemlerle (Chudnovsky algoritması / `y-cruncher` gibi) bulmak için:
- Önceki 1,8 trilyon basamağın **tamamını** baştan sona hesaplamak gerekir,
- Bunun için **terabaytlarca RAM veya NVMe RAID disk alanı** ve günlerce süren yüksek güçlü sunucu kümesi gerekir.

Bizim kurduğumuz **WERR-Pi / WERR-Log6** sistemi ise **BBP-tipi (Bailey–Borwein–Plouffe) ve Bellard izole basamak çıkarma** ailesini, `werr` kütüphanesinin *"Zero-VRAM"* felsefesiyle birleştirerek bambaşka bir yol izler:
- Önceki hiçbir basamağı hesaplamadan ve saklamadan doğrudan hedef konuma (örneğin **6.000.000.000.000. bite**) atlar.
- Çalışırken diskte **0 bayt** geçici alan, ekran kartında ise sabit **$O(1)$ = 32 KB VRAM** tüketir.
- Üstelik tüketici sınıfı modern NVIDIA GPU'ların (Ada Lovelace / RTX 40 serisi) en büyük mimari darboğazı olan **1:64 FP64 (`double`) kısıtını tamamen aşmak için** `double` kayan nokta aritmetiğini çekirdekten tamamen söküp attık (**Zero-FP64**) ve tüm hesaplamayı **128-bit işaretsiz sabit noktalı (`u64 hi, u64 lo`) tam sayı aritmetiği** üzerine yeniden inşa ettik.

### Proje Boyunca İzlenen Mühendislik Yolculuğu
1. `werr` v0.5.2 deposu klonlandı ve çekirdek karar motoru (`WerrEngine`) ile modüler denetim mantığı incelendi.
2. Windows ortamında 8 GB'lık CUDA Toolkit / Visual Studio kurmadan, yalnızca `nvidia-cuda-nvrtc-cu12` + sistemin `nvcuda.dll` sürücüsüyle çalışma anında yerel `sm_89` makine kodu üreten **Sıfır-SDK CUDA JIT hattı**, ayrıca WinLibs GCC 16.2.0 (C11/OpenMP) ve Rust 1.100.1 (`std::thread::scope`) yerel motorları kuruldu.
3. CUDA çekirdeği **v1 (53-bit `double`) → v2 (106-bit FP64 Double-Double) → v3 (Zero-FP64 128-bit) → v4.1 (Warp-Uniform Üst-5-Bit Tohumlamalı Montgomery + Birleşik Möller–Granlund 128-bit Bölme)** aşamalarından geçirilerek başlangıca göre **~1.995× hızlandırıldı** ve aynı anda hassasiyeti **128 bite** çıkarıldı.
4. **$\pi$ @ 400.000.000.000. bit (`hex #100.000.000.000`)** hız ve doğrulama testi **118,13 saniyede** tamamlanarak **27 doğrulanmış hex hane (108 ardışık bit)** elde edildi.
5. Aynı Zero-FP64 128-bit motor, cebirsel taban katlama (**WERR-Log6**) yöntemiyle genişletilerek 6 temel doğal logaritma sabitini ($\ln 2, \ln 3, \ln 5, \ln 6, \ln 7, \ln 10$) tek geçişte çıkaran motor yazıldı.
6. **6.000.000.000.000. bit (`hex #1.500.000.000.000`, ~1,806 trilyon ondalık basamak derinliği)** konumunda iki bağımsız **5 trilyon işlemlik** koşu (toplam **10 trilyon modüler üs alma + 128-bit bölme** ≈ **~9 katrilyon GPU tam sayı komutu**) **80,10 dakikada** (`0,1083 kWh` enerjiyle) tamamlandı, tüm dosyalar **SHA-256** ile mühürlendi ve **5 katmanlı sıfır-güven bağımsız denetimden** sıfır hatayla geçti.

---

## 2. Ne İşe Yarar? (Gerçek Dünya ve Bilimsel Uygulama Alanları)

Bu çalışma yalnızca "bir sayının uzak basamaklarını bulmak" değil; hem **hesaplamalı matematik** hem de **GPU sistem mühendisliği** açısından doğrudan kullanılabilen somut araçlar üretir:

1. **Dev Ardışık Dünya Rekorlarının Bağımsız Doğrulanması (Independent Spot-Checking):**
   - `y-cruncher` ile yapılan 100–300 trilyon basamaklık $\pi$ veya trilyon basamaklık $\ln(k)$ rekorlarının geçerli sayılabilmesi için farklı bir algoritma/donanımla bağımsız doğrulama şarttır.
   - Bütün 100+ TB'lık hesabı ikinci kez yapmak yerine, WERR-Pi / WERR-Log6 gibi bir $O(1)$-bellekli izole motor, tek bir tüketici GPU'su üzerinde doğrudan son basamakların doğruluğunu bağımsız olarak denetleyebilir.

2. **Tüketici GPU'larda FP64 Darboğazını Aşma Tasarım Şablonu (Zero-FP64 128-Bit Pattern):**
   - NVIDIA GeForce (Ada Lovelace / Blackwell), Apple Silicon ve çoğu tüketici/uç (edge) GPU'da 64-bit kayan nokta (`FP64`) birimleri bilerek 1:64 oranında kısılmıştır.
   - Geliştirdiğimiz **FP32-tohumlu Möller–Granlund + 64-bit Montgomery + 128-bit sabit noktalı akümülatör** mimarisi; yüksek hassasiyetli sayısal entegrasyon, kriptografik modüler aritmetik, kafes (lattice) tabanlı kripto analiz ve deneysel sayı teorisi iş yüklerinin pahalı H100/B200 veri merkezi kartları yerine ucuz tüketici GPU'larında **3,5×–4× daha hızlı ve daha yüksek hassasiyetle** koşması için doğrudan yeniden kullanılabilir bir kalıp sunar.

3. **Deterministik Donanım & GPU Sessiz Veri Bozulması (SDC) Stres Testi:**
   - 80 dakika boyunca `%99,95` GPU yükü ve `86 °C` sıcaklık altında yapılan **10 trilyon** modüler üs alma işleminde, tek bir transistörün veya register'ın üreteceği 1 bitlik hata (`Silent Data Corruption`) nihai 128-bit toplamı anında değiştirir.
   - +1 kaydırılmış çapraz kontrol ile birleştiğinde bu çekirdek, GPU silikonu, VRAM/L1 önbellek ve termal kararlılık için **sıfır bellek bant genişliği bağımlı, saf ALU stres ve doğruluk testi** olarak kullanılabilir.

4. **Deneysel Matematik ve Sabitlerin Normalite Araştırmaları:**
   - $\pi$ ve $\ln(2), \ln(3), \ln(5), \ln(6), \ln(7), \ln(10)$ gibi aşkın sayıların ikili/onaltılık tabanda *normal* olup olmadığı hâlâ açık bir matematik problemidir.
   - Trilyonluk derinliklerde çıkarılan ve kriptografik olarak mühürlenen doğrulanmış bit dizileri, bu sabitlerin istatistiksel rastgelelik/normalite analizlerine ve açık referans tablolarına doğrulanmış girdi sağlar.

5. **Sıfır-Altyapılı Dağıtık ve Enerji Verimli Vatandaş Bilimi (Citizen Science):**
   - `32 KB` sabit VRAM, `0 bayt` disk ve satır bazlı devam-edilebilir (resumable) JSONL checkpoint tasarımı sayesinde, herhangi bir sunucu kümesi kurmadan ev bilgisayarları arasında paralel dağıtık hesaplama (BOINC benzeri) yapılabilir.
   - 10 trilyon işlemin toplam enerji maliyeti yalnızca **`0,1083 kWh`**'tir (~100 W'lık bir ampulün 1 saat yanması kadar).

---

## 3. Makalenebilir Değerler ve Özgün Bilimsel/Mühendislik Katkıları

Bu projeden doğrudan teknik bir makale veya arXiv ön-baskısı (`cs.DC`, `cs.MS`, `math.NT`) çıkarılabilecek **5 özgün ve ölçülebilir katkı** üretilmiştir:

| # | Özgün Katkı | Ölçülen Nicel Değer | Neden Makalenebilir? |
| :-: | :--- | :--- | :--- |
| **K1** | **Ada Lovelace (SM 8.9) Üzerinde Zero-FP64 128-Bit Sabit Noktalı BBP/Bellard Mimarisi** | FP64 Double-Double'a (`v2`) göre **~4,0× hızlanma** (`99,8M` → `399,1M terim/sn`) + **+22 bit daha fazla hassasiyet** (`106 bit` → `128 bit`) | Literatürdeki çoğu GPU BBP/Bellard uygulaması 53-bit `double` (10⁹ sonrası sapar) veya 106-bit FP64 DD (tüketici GPU'da 1:64 darboğazına takılır) kullanır. Sıfır FP64 ile hem hızı 4× artırıp hem hassasiyeti 128 bite çıkarmak doğrudan karşılaştırmalı bir mimari sonuçtur. |
| **K2** | **Birleşik Möller–Granlund Tersleyici + Warp-Uniform Üst-5-Bit Montgomery Tohumlama** | Terim başına **0 donanım bölmesi (`%`, `/`)**, **5 kare/ikileme adımı tasarrufu**, 12 yerine **2 adet 64-bit çarpımla** `mont_inv64` | Aynı `invert_norm64` çağrısının hem Montgomery tohumlamasında hem de 128-bit kesirli bölümde (`r << 128 / m`) yeniden kullanılması, PTX register baskısını ve döngü maliyetini ciddi ölçüde düşürür (`v3`: `1,13 sn` → `v4.1`: `1,002 sn`). |
| **K3** | **WERR-Log6 Cebirsel Taban Katlama (6 Sabit Tek Geçişte)** | 6 doğal logaritma ($\ln 2, 3, 5, 6, 7, 10$) toplamda yalnızca **`0,833 × b`** modexp ile eşzamanlı hesaplanır (ayrı ayrı hesaplamaya göre **~3×–4× toplam iş tasarrufu**) | $A = A_{\text{odd}} + D/2$ ve $B, C = S_{8,\text{odd}} \mp S_{8,\text{even}}$ ayrıştırması, `B` ve `C` serilerini tek bir `pow2_mod` döngüsünde birleştirir ve çıktı üzerinde bedava mod-1 cebirsel çapraz kontrol ($\ln 2 + \ln 3 \equiv \ln 6$, $\ln 2 + \ln 5 \equiv \ln 10$) sunar. |
| **K4** | **Sıfır-SDK NVRTC Dinamik Derleme & Çoklu-Backend Hibrid Orkestrasyon** | 8 GB CUDA Toolkit / VS olmadan saf Python + `nvidia-cuda-nvrtc-cu12` ile anlık `sm_89` SASS üretimi; 4 backend (`CUDA`, `Rust`, `C11/OpenMP`, `Python`) + `Hybrid GPU+CPU` + `WerrEngine` GAP-0331 denetimi | Tek komutla yeniden üretilebilirlik (reproducibility) ve Windows/Linux taşınabilirliği açısından modern bilimsel yazılım mühendisliği standardı sunar. |
| **K5** | **5 Katmanlı Sıfır-Güven Doğrulama ve Kriptografik Mühürleme Protokolü** | 6 trilyonuncu bit ölçeğinde GPU çıktısı vs saf Python `pow()` **9/9 dilimde 128/128 bit birebir eşleşme** + SHA-256 manifest | İzole GPU hesaplamalarında "silent overflow" veya "hardware bit-flip" şüphesini matematiksel ve kriptografik olarak kapatan tekrarlanabilir bir doğrulama çerçevesi tanımlar. |

### Önerilen Makale Başlığı & Hedef Mecralar
- **Önerilen Başlık:** *"Zero-FP64 128-Bit Fixed-Point BBP-Type Digit Extraction on Consumer Ada Lovelace GPUs: Reaching the 6-Trillionth Bit of Six Fundamental Logarithms in 32 KB VRAM"*
- **Uygun Yayın Kanalları:**
  - **arXiv:** `cs.DC` (Distributed, Parallel, and Cluster Computing) + `math.NT` (Number Theory)
  - **Konferans / Dergi:** IEEE HPEC (High Performance Extreme Computing), ACM Transactions on Mathematical Software (TOMS), Experimental Mathematics, Journal of Parallel and Distributed Computing (JPDC)

---

## 4. Elde Edilen Başarılar ve Rekorlar (Bilimsel Dürüstlükle Sınıflandırılmış)

> [!IMPORTANT]
> **Bilimsel Dürüstlük Notu (Ardışık vs. İzole Rekor Ayrımı):**  
> Matematik sabitlerinde iki ayrı rekor kategorisi vardır:
> 1. **Ardışık (Sequential) Rekorlar (`y-cruncher` vb.):** İlk basamaktan hedef basamağa kadar *tüm* haneleri kesintisiz hesaplar (TB'larca RAM/disk gerektirir).
> 2. **İzole (BBP-Tipi) Basamak Rekorları:** Önceki basamakları hesaplamadan doğrudan $n$. ikili/onaltılık basamağa atlar ($O(1)$ bellek).  
> Bizim başarılarımız **2. kategoriye (İzole Basamak Çıkarma)** ve **tüketici tek-GPU verimlilik/mimarî performans** sınıfına girer.

### A. WERR-Log6 — 6.000.000.000.000. Bit (`hex #1.500.000.000.000`) Eşzamanlı 6-Sabit Başarısı
- **Konum:** 0-tabanlı **6.000.000.000.000. bit** = **1.500.000.000.000. hex basamağı**
- **Ondalık Derinlik Eşdeğeri:** **`1.806.179.973.984`** (~**1,81 trilyon ondalık basamak derinliği**)
  - Yayımlanmış ardışık rekorlarla derinlik kıyası: $\ln(3)$ (~600 milyar hane) derinliğinin **~3× ötesinde**, $\ln(2)$ (~1,2 trilyon hane) kilometre taşının **~1,5× ötesinde**, $\ln(5), \ln(6), \ln(7)$ sabitlerinin kamuya açık tipik derinliklerinin çok ötesinde.
- **Özgün Rekor Niteliği:** Tek bir 80 W dizüstü bilgisayar GPU'sunda, `32 KB` sabit VRAM ve `0,1083 kWh` enerjiyle **6 temel doğal logaritmayı eşzamanlı olarak 6 trilyonuncu bitte** çıkaran ve **iki bağımsız 5-trilyonluk geçiş + saf Python 128-bit denetimi + SHA-256 mührü** ile belgeleyen ilk kayıtlı çalıştırma.

| Sabit | 1. Hex Hane (`#1,5T+1`) | İlk 4 Bit (`#6T+1..4`) | Bağımsız Doğrulanmış Hex Dizisi | Doğrulanmış Hassasiyet | Ham Ana Çıktı (30 Hex) | Ham +1 Kaydırılmış Çıktı (30 Hex) |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **$\ln(2)$** | **`D`** | `1101` | `DE88285F7D8234FF4CF79` | **21 hex (84 bit)** | `DE88285F7D8234FF4CF79632CD5C16` | `E88285F7D8234FF4CF798C1A2999B4` |
| **$\ln(3)$** | **`7`** | `0111` | `7DEE7C6BAD525E1C7B74` | **20 hex (80 bit)** | `7DEE7C6BAD525E1C7B74ED7F9AFF08` | `DEE7C6BAD525E1C7B74F155DB00429` |
| **$\ln(5)$** | **`C`** | `1100` | `CB1CE342860B2340DFF32` | **21 hex (84 bit)** | `CB1CE342860B2340DFF327B7C27A6F` | `B1CE342860B2340DFF32CD56D390EB` |
| **$\ln(6)$** | **`5`** | `0101` | `5C76A4CB2AD4931BC86C8` | **21 hex (84 bit)** | `5C76A4CB2AD4931BC86C83B2685B1E` | `C76A4CB2AD4931BC86C8A177D99DDD` |
| **$\ln(7)$** | **`8`** | `1000` | `88A93D54744EB2500001` | **20 hex (80 bit)** | `88A93D54744EB25000010BEBDD22F2` | `8A93D54744EB250000112BE15EF5E4` |
| **$\ln(10)$** | **`A`** | `1010` | `A9A50BA2038D58402CEA` | **20 hex (80 bit)** | `A9A50BA2038D58402CEABDEA8FD685` | `9A50BA2038D58402CEAC5970FD2A9F` |

### B. WERR-Pi v4.1 — $\pi$ @ 400.000.000.000. Bit (`hex #100.000.000.000`) Hız & Verimlilik Kilometre Taşı
- **Doğrulanmış 27 Hex Hane (108 Ardışık Bit):**
  ```text
  hex #100,000,000,000 (bit #400,000,000,000):  9C381872D27596F81D0E48B95A6
  ```
- **Ana Koşu (Bellard v4.1):** `40.000.000.020` Bellard terimi (`280 milyar` modexp+div128) → **`118,133 sn`** (`338,60M terim/sn` = **`2,370 milyar modexp+div128/sn`**)
- **+1 Kaydırılmış Çapraz Doğrulama:** `118,357 sn` (`337,96M terim/sn` = `2,366 milyar modexp+div128/sn`)
- **Tepe Hız (4 Milyar-Bit Koşusunda):** **`399,1M Bellard terim/sn`** (**`~2,794 milyar modexp+div128/sn`**)
- **Enerji Verimliliği:** **`3,96M Bellard terim/sn/Watt`** (**`27,73M ops/sn/Watt`**), koşu başına **`0,002805 kWh`** (`10,10 kJ`)

### C. Tek Gün / Tek Laptop Toplam Hesaplama Hacmi
- Aynı gün, aynı dizüstü bilgisayarda doğrulamalarla birlikte toplam **>10,56 trilyon** 64-bit modüler üs alma + 128-bit bölme işlemi (**~9,5 katrilyon GPU tam sayı komutu**), toplam **`~0,114 kWh`** elektrik enerjisiyle, **0 bayt** disk aşınması ve **0 donanım/yazılım hatasıyla** tamamlanmıştır.

---

## 5. Sistem Mimarisi ve Matematiksel Temeller (En İnce Ayrıntısına Kadar)

```mermaid
flowchart TD
    U["Kullanıcı / CLI / Script"] --> O["WerrPiOrchestrator + WerrEngine (v0.5.2)"]
    O -->|"GAP-0331 Modüler Audit & Chunk Planı"| C["JSONL 128-Bit Checkpoint Motoru"]
    O --> B1["CUDA v4.1 Zero-FP64 128-Bit (NVRTC JIT sm_89)"]
    O --> B2["Rust v2 106-Bit DD (32 Thread)"]
    O --> B3["C11/OpenMP v2 106-Bit DD (Statik MinGW DLL)"]
    O --> B4["Saf Python 106-Bit / Exact pow() Denetleyici"]
    B1 --> K1["WERR-Pi Bellard Kernel (7 Terim / k)"]
    B1 --> K2["WERR-Log6 Kernel (A_odd, F_D, B&C)"]
    K1 --> V["5 Katmanlı Sıfır-Güven Denetim + SHA-256 Mühür"]
    K2 --> V
```

### 5.1. Bellard $\pi$ Formülü (WERR-Pi)
Fabrice Bellard'ın (1997) 10-bit adımlı formülü, klasik BBP'den (4-bit adım) ~%43 daha hızlıdır:
$$\pi = \frac{1}{2^6} \sum_{k=0}^{\infty} \frac{(-1)^k}{2^{10k}} \left( -\frac{2^5}{4k+1} - \frac{1}{4k+3} + \frac{2^8}{10k+1} - \frac{2^6}{10k+3} - \frac{2^2}{10k+5} - \frac{2^2}{10k+7} + \frac{1}{10k+9} \right)$$
Hedef $n$. onaltılık basamak ($b = 4n$. bit) için $\{16^n \pi\} = \{2^{4n} \pi\} \pmod 1$ hesaplanır. Her $k$ teriminde 7 adet tek payda ($4k+1, 4k+3, 10k+1, 10k+3, 10k+5, 10k+7, 10k+9$) için $2^{e} \bmod m$ ve ardından 128-bit kesirli bölüm $\lfloor (r \cdot 2^{128}) / m \rfloor$ hesaplanıp işaretsiz 128-bit tamsayı taşması (`mod 2^128`) ile toplanır.

### 5.2. WERR-Log6 Cebirsel Taban Katlama Matematiği
Altı doğal logaritmanın tamamı yalnızca **4 temel seri** ($A, B, C, D$) üzerinden tam tamsayı lineer bileşimleriyle ifade edilir:
$$A = \ln\!\left(\frac{4}{3}\right) = \sum_{k=1}^{\infty} \frac{1}{k \cdot 4^k}, \qquad D = \ln\!\left(\frac{16}{15}\right) = \sum_{m=1}^{\infty} \frac{1}{m \cdot 16^m}$$
$$B = \ln\!\left(\frac{9}{8}\right) = \sum_{k=1}^{\infty} \frac{(-1)^{k-1}}{k \cdot 8^k}, \qquad C = \ln\!\left(\frac{8}{7}\right) = \sum_{k=1}^{\infty} \frac{1}{k \cdot 8^k}$$

Burada iki kritik cebirsel katlama uygulanır:
1. **$A$ serisinin tek/çift ayrıştırması:** $k = 2m$ çift terimleri tam olarak $\frac{1}{2} \sum \frac{1}{m \cdot 16^m} = \frac{1}{2} D$ verir! Dolayısıyla $A_{\text{odd}}$ (yalnızca $k = 2j+1$) ve $F_D = \frac{1}{2} D$ hesaplandığında hem $A = A_{\text{odd}} + F_D$ hem de $D = 2 F_D$ tek seferde elde edilir.
2. **$B$ ve $C$ serilerinin birleştirilmesi:** Her iki seri de $k \cdot 8^k$ paydasını paylaşır; tek fark $B$'deki işaret değişimidir. Tek çekirdekte $S_{8,\text{odd}}$ ve $S_{8,\text{even}}$ biriktirilerek:
   $$B = S_{8,\text{odd}} - S_{8,\text{even}}, \qquad C = S_{8,\text{odd}} + S_{8,\text{even}}$$
   hiç ekstra modexp yapılmadan aynı döngüden çıkarılır.

Sonuçta 6 sabitin tamamı tek geçişte:
$$\ln 2 = 2A + B, \quad \ln 3 = 3A + 2B, \quad \ln 5 = 5A + 2B - D$$
$$\ln 6 = 5A + 3B, \quad \ln 7 = 6A + 3B - C, \quad \ln 10 = 7A + 3B - D$$
- Toplam modexp sayısı: $b/4\ (\text{A\_odd}) + b/4\ (\text{F\_D}) + b/3\ (\text{B\&C}) = \mathbf{\frac{5}{6} b \approx 0{,}8333 \cdot b}$.
- `b = 6.000.000.000.000` için tam olarak **`5.000.000.000.114`** modexp+div128!

### 5.3. Zero-FP64 128-Bit CUDA v4.1 İç Döngü Mühendisliği
- **Sıfır FP64:** Çekirdekte tek bir `double` komutu yoktur.
- **128-Bit Sabit Nokta (`struct u128 { u64 hi, lo; }`):** $[0, 1)$ aralığındaki her kesirli sayı $\lfloor x \cdot 2^{128} \rfloor$ olarak saklanır. Modulo-1 indirgemesi (`x mod 1`) **bedavadır** — işaretsiz 128-bit toplamanın doğal taşması tam olarak $\pmod 1$ işlemini dallanmasız 4 PTX komutuyla yapar.
- **Birleşik Möller–Granlund Tersleyici (`invert_norm64`):** Payda $m$ normalize edilerek ($d = m \ll \text{clz}(m)$) tek bir FP32 `__frcp_rn` başlangıç tahmini ve 2 tam sayı Newton yinelemesiyle $v = \lfloor (2^{128}-1)/d \rfloor - 2^{64}$ bulunur. Bu tek ters değeri **hem** Montgomery tohumlamasında **hem de** 128-bit bölümde (`div128_from_inv`) kullanılarak 64-bit donanım bölmesi tamamen yok edilir.
- **Warp-Uniform Üst-5-Bit Montgomery (`pow2_mod_odd_v4`):** $m^{-1} \bmod 2^{64}$ hesabı 32-bit hızlı Newton yinelemesiyle (2 adet 64-bit çarpım) yapılır; üssün en yüksek 5 biti doğrudan başlangıç tohumlamasına gömülerek terim başına 5 kare/ikileme adımı atlanır.
- **Konfigürasyon:** `threads_per_block = 64`, `grid = 16 × SM_count` veya uyarlamalı bloklar, çıktı akümülatörü yalnızca `32 KB` sabit VRAM.

---

## 6. Performans Evrimi ve Ayrıntılı Telemetri

### 6.1. Aynı Donanımda Motor Evrimi (`v0` → `v4.1`, Bellard $\pi$)

| Sürüm | Hassasiyet | 4 Milyar-Bit (`hex 10⁹`) | 40 Milyar-Bit (`hex 10¹⁰`) | 400 Milyar-Bit (`hex 10¹¹`) | Tepe Hız (`terim/sn`) | `v0`'a Göre Hızlanma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v0 Python (`32T`)** | 53-bit | *~3,5 saat* | *~35 saat* | *~16 gün* | `~200K` | `1×` |
| **v1 C11 / Rust (`32T`)** | 53-bit / 106-bit | *~2,2 dk* | *~25 dk* | *~4,5 saat* | `~3,1M` | `~15×` |
| **v1 CUDA (`double`)** | 53-bit *(10⁹'da sapar)* | `2,02 sn` | *~20 sn* | *güvenilmez* | `197,6M` | `~988×` |
| **v2 CUDA (106-bit FP64 DD)** | 106-bit (~20 hex) | `4,01 sn` | `43,09 sn` | *~7,5 dk* | `99,8M` | `~499×` |
| **v3 CUDA (Zero-FP64 128-bit)** | **128-bit (28–31 hex)** | `1,13 sn` | `12,72 sn` | *~132 sn* | `353,4M` | `~1.767×` |
| **v4.1 CUDA (Warp-Uniform 128-bit)** | **128-bit (27–31 hex)** | **`1,002 sn`** | **`~11,5 sn`** | **`118,13 sn`** | **`399,1M`** | **`~1.995×`** |

### 6.2. Gerçek Donanım Telemetrisi (`nvidia-smi` Örneklemeleri)

| Telemetri Metriği | $\pi$ 400B-Bit (Ana) | $\pi$ 400B-Bit (+1) | Log6 6T-Bit (Ana) | Log6 6T-Bit (+1) | Log6 6T-Bit Toplam |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`nvidia-smi` Örnek Sayısı** | `110` | `110` | `1.140` | `1.166` | **`2.306`** |
| **64-bit ModExp + 128-bit Div** | `280,0B` | `280,0B` | `5.000,0B` | `5.000,0B` | **`10.000,0B` (10T)** |
| **Süre (Wall Time)** | `118,133 sn` | `118,357 sn` | `2.376,03 sn` (`39,60 dk`) | `2.430,23 sn` (`40,50 dk`) | **`4.806,26 sn` (`80,10 dk`)** |
| **Sürdürülebilir Hız (`ops/sn`)** | `2,370 B/s` | `2,366 B/s` | `2,104 B/s` | `2,057 B/s` | **`2,081 B/s`** |
| **GPU Kullanımı (Ort.)** | `99,7%` | `99,6%` | `99,9%` | `100,0%` | **`99,95%`** |
| **SM Saat Hızı (Ort. / Tepe)** | `2460,7 / 2550 MHz` | `2462,6 / 2550 MHz` | `2477,9 / 2550 MHz` | `2455,0 / 2550 MHz` | `2466 MHz` ort. |
| **Güç Tüketimi (Ort. / Tepe)** | `85,48 / 91,95 W` | `85,89 / 89,12 W` | `82,43 / 90,56 W` | `79,83 / 87,54 W` | **`81,11 W` ort.** |
| **Sıcaklık (Ort. / Tepe)** | `86,1 / 87,8 °C` | `86,2 / 87,8 °C` | `86,1 / 88,2 °C` | `86,2 / 88,3 °C` | Kararlı (0 çökme) |
| **Verimlilik (`ops/sn/Watt`)** | `27,73M` | `27,54M` | `25,53M` | `25,77M` | **`25,65M`** |
| **Toplam Enerji (`kWh`)** | `0,002805` | `0,002824` | `0,0544` | `0,0539` | **`0,1083 kWh`** |
| **Sabit VRAM / Geçici Disk** | `32 KB / 0 B` | `32 KB / 0 B` | `32 KB / 0 B` | `32 KB / 0 B` | **`32 KB / 0 B`** |

---

## 7. Karşılaşılan ve Çözülen 8 Kritik Mühendislik Hatası

Geliştirme sürecinde karşılaşılan ve sistematik testlerle yakalanıp tamamen giderilen teknik sorunların tam kaydı:

1. **Yanlış Referans Tablosu (`KNOWN_PI_HEX[10000]`):** [verifier.py](../werrpi/verifier.py) içinde başlangıçta hatalı girilen `68981C3645` değeri Machin formülüyle bağımsız hesaplanarak doğru `8AC8FCFB80` değerine güncellendi.
2. **Windows NVRTC DLL Yükleme Hatası (`nvrtc-builtins64_129.dll`):** [cuda_driver.py](../werrpi/cuda_driver.py) ve [log6_cuda.py](../werrpi/log6_cuda.py) içinde NVRTC `bin/` dizini `PATH` başına eklenip `nvrtc-builtins*.dll` dosyası `ctypes.WinDLL` ile önceden yüklendi.
3. **MinGW C DLL Çalışma Zamanı Eksikliği (`libgomp-1.dll`):** [build.py](../werrpi/build.py) içinde GCC derleme bayrakları `-static -static-libgcc -fno-fast-math -ffp-contract=off` yapılarak bağımlılıksız statik `werrpi_c.dll` üretildi.
4. **106-Bit Double-Double `dd_frac_mod1` $2^{-54}$ ULP Hassasiyet Kaybı:** Negatif `x.hi` değerlerinde `x.hi -= floor(x.hi)` işlemi $2^{-53}$ altındaki bitleri yuvarlayarak siliyordu. CUDA, C, Rust ve Python backend'lerinin tamamında hatasız `dd_add_d(x, -f)` ve `two_sum` kullanılarak tam 106-bit hassasiyet geri kazanıldı.
5. **Hybrid Modda CUDA Error `201` (`CUDA_ERROR_INVALID_CONTEXT`):** GPU ve CPU paralel çalıştırıldığında farklı Python thread'lerinin CUDA bağlamını kaybetmesi, `_run_kernel_u128` içinde `self._lock` altında `cuCtxSetCurrent(self._ctx)` çağrısıyla çözüldü.
6. **`mont_sqr_fast` Manuel 32-Bit Bölme Regresyonu:** Karesel Montgomery çarpımını elle 32-bit parçalara ayırmanın PTX'in yerel `a*a` + `__umul64hi(a,a)` komutlarından daha yavaş olduğu (`1,144 sn` vs `1,033 sn`) ölçülerek regresyon iptal edildi.
7. **Kritik 32-Bit İşaretli Taşma Hatası (`(int)exp <= max_k`):** `v4.1` çekirdeğinde `exp = 4.000.000.000` gibi büyük üslerde `(int)exp` negatif değer (`-294.967.296 <= max_k`) üreterek küçük-$m$ terimlerini bozuyordu. `exp <= (u64)max_k` işaretsiz karşılaştırmasıyla [cuda_driver.py](../werrpi/cuda_driver.py), [werrpi_bellard.cu](../werrpi/native/cuda/werrpi_bellard.cu) ve [log6_cuda.py](../werrpi/log6_cuda.py) dosyalarında kalıcı olarak düzeltildi.
8. **PowerShell Tek-Satır Kaçış Kısıtı:** Karmaşık betikler doğrudan bağımsız `.py` modülleri olarak (`scripts/`) yazılarak tam tekrarlanabilirlik sağlandı.

---

## 8. 5 Katmanlı Sıfır-Güven (Zero-Trust) Bağımsız Doğrulama Raporu

Sonuçların doğruluğu yalnızca GPU çıktısına bakılarak değil, [independent_audit_6tbit.py](../scripts/independent_audit_6tbit.py) ile **5 tamamen bağımsız katmanda** sıfır-güven yaklaşımıyla sınanmış ve **%100 geçmiştir**:

1. **Katman 1 — Checkpoint Bölüntü Bütünlüğü ve Sıfırdan Yeniden Toplama:**
   - [werr_log6_6Tbit_pos0.jsonl](../benchmarks/werr_log6_6Tbit_pos0.jsonl) ve [werr_log6_6Tbit_pos1.jsonl](../benchmarks/werr_log6_6Tbit_pos1.jsonl) dosyalarının tamamı taranıp tüm aralığın (`A_odd`, `F_D`, `B&C`) **0 boşluk ve 0 çakışma** ile %100 kesintisiz kapsandığı ve Python'da yeniden toplandığında [werr_log6_6Tbit_record.json](../benchmarks/werr_log6_6Tbit_record.json) içindeki 6 sabitin 30 hex hanesiyle birebir tuttuğu doğrulandı.
2. **Katman 2 — GPU vs Saf Python `pow(2, e, odd_k)` (6 Trilyonuncu Bit Ölçeğinde):**
   - Hiçbir Montgomery, Möller–Granlund veya CUDA kodu kullanmadan Python'un yerleşik `pow()` ve `(r << 128) // odd_k` tam sayı bölmesiyle 3 çekirdeğin baş, orta ve kuyruk dilimlerinden 5.000'er terim karşılaştırıldı → **9/9 dilim 128/128 bit birebir aynı:**
     - `A_odd START (j=0)`: `917EE00C42117649188DC644BA6F83C3` (128/128 bit)
     - `A_odd MID (j=750B)`: `C28F5FC7FDE10D27147ED5B9AE7E136A` (128/128 bit)
     - `A_odd TAIL (j=1,5T-2500)`: `6B37B40098FB4A73434722707E151D33` (128/128 bit)
     - `F_D START (m=1)`: `56A2705551F92834BF289308C223B1B8` (128/128 bit)
     - `F_D MID (m=750B)`: `0A8329CF2DED2297A83891B98242339F` (128/128 bit)
     - `F_D TAIL (m=1,5T-2500)`: `4EAECF1E52D5AE46DFC0771D5DC3B41D` (128/128 bit)
     - `B&C START (k=1)`, `MID (k=1,0T)`, `TAIL (k=2,0T-2500)`: `odd + even` tamamı 128/128 bit birebir aynı.
3. **Katman 3 — Standart `Decimal(prec=1400)` Referans Doğrulaması:**
   - `hex #100` ve `hex #1000` konumlarında 6 sabitin tamamı standart `Decimal.ln()` ile ≥24 hex haneye (96+ bit) kadar birebir eşleşti.
4. **Katman 4 — Cebirsel Mod-1 Kapanışı ve +1 Kaydırılmış Çakışma:**
   - $\ln(2) + \ln(3) \equiv \ln(6) \pmod 1$ → **`diff = 0 ULP`**
   - $\ln(2) + \ln(5) \equiv \ln(10) \pmod 1$ → **`diff = 0 ULP`**
   - 6 sabitin tamamında `pos0` ve `pos1` dizileri 20–21 hex haneye (80–84 bit) kadar birebir örtüştü (tesadüfi eşleşme olasılığı $< 2^{-80} \approx 8 \times 10^{-25}$).
5. **Katman 5 — Kriptografik SHA-256 Manifest Doğrulaması:**
   - [WERRPI_SEAL_MANIFEST.json](../benchmarks/WERRPI_SEAL_MANIFEST.json) içindeki 10/10 dosyanın tamamı bayt-bayt doğrulandı (`0` bozulma).

---

## 9. Ölçeklenme Projeksiyonları (Daha Büyük Donanımlarda Nereye Gidilebilir?)

Ölçülen gerçek RTX 4060 Laptop hızı ve $O(n \log n)$ üs bit uzunluğu büyümesi baz alınarak:

| Hedef Derinlik ($\pi$ Bellard v4.1) | Bit Konumu | 1× RTX 4060 Laptop (Ölçülen) | 1× RTX 4090 (~5,3× tahm.) | 8× RTX 4090 Sunucu (~42× tahm.) |
| :--- | :---: | :---: | :---: | :---: |
| `hex 10¹¹` | **400 Milyar. bit** | **`1,97 dk` (Doğrulandı)** | ~22 sn | ~2,8 sn |
| `hex 10¹²` | **4 Trilyon. bit** | **~21,3 dk** | ~4,0 dk | ~30 sn |
| `hex 10¹³` | **40 Trilyon. bit** | **~3,8 saat** | ~43 dk | ~5,4 dk |
| `hex 10¹⁴` | **400 Trilyon. bit** | **~1,7 gün** | ~7,7 saat | ~58 dk |
| `hex 10¹⁵` | **4 Katrilyon. bit** | **~18,4 gün** | ~3,5 gün | **~10,5 saat** |
| `hex 10¹⁶` | **40 Katrilyon. bit** | **~198 gün** | ~37,4 gün | **~4,7 gün** |

*(128-bit sabit nokta mimarimiz $m < 2^{63}$, yani $10^{18}$ bitin ötesine kadar taşmadan ölçeklenecek tavan kapasitesine sahiptir.)*

---

## 10. Tam Dosya Envanteri ve SHA-256 Kriptografik Mühür Tablosu

### Mühürlü Dosyalar (`benchmarks/WERRPI_SEAL_MANIFEST.json`)

| Dosya | Boyut (Bayt) | SHA-256 Özeti |
| :--- | :---: | :--- |
| [werr_log6_6Tbit_record.json](../benchmarks/werr_log6_6Tbit_record.json) | `3.962` | `fb5bae471e50adeabc00dc23f42599496276dafc3df8c89c87659dc0dd6d103c` |
| [werr_log6_6Tbit_pos0.jsonl](../benchmarks/werr_log6_6Tbit_pos0.jsonl) | `31.574` | `0692ae2086f17ab0662c8f1b7087f18f051b338bf74ee226330c1213074de043` |
| [werr_log6_6Tbit_pos1.jsonl](../benchmarks/werr_log6_6Tbit_pos1.jsonl) | `31.574` | `1d1ffbd57cfa43849da100350f649e21dfef651f4bd49ca8f9dbe9348ce7a879` |
| [werrpi_400b_telemetry.json](../benchmarks/werrpi_400b_telemetry.json) | `1.908` | `9577cd4da6ee46fe92d3a740b987a230c197329cc6f7332e4425963effc1d4a0` |
| [werrpi_400b_pos0.jsonl](../benchmarks/werrpi_400b_pos0.jsonl) | `5.158` | `e278f7a7da031385c5a38dc6fafe4ad94cc0d97b1219e3ab253b98399337f304` |
| [werrpi_400b_pos1.jsonl](../benchmarks/werrpi_400b_pos1.jsonl) | `5.152` | `97613c5f2a05712da9c36d4e46068dca9692a6f8f71c8ad59cf54e794853ca44` |
| [WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md](../docs/WERR_LOG6_6TBIT_RECORD_CERTIFICATE.md) | `5.448` | `89aa2db95ce6f0b6c43f09381e3ad64a097be193336696edbb3a8adbfddb3fd4` |
| [WERRPI_RTX4060_BENCHMARK.md](../docs/WERRPI_RTX4060_BENCHMARK.md) | `6.083` | `2cdf290889b9913f77ba8e6a9d8b986f92d52e5f3593ffd665edeb0effd975c8` |
| [cuda_driver.py](../werrpi/cuda_driver.py) | `22.694` | `67efffaa682e2bcbcae848be1c04e331ac9ad1e1a43e551b104bc1711e1251ae` |
| [log6_cuda.py](../werrpi/log6_cuda.py) | `23.032` | `87ec03742c4935f2b052c2f1969f65b93026d6777af4e21cff4ea1a8389961c2` |

### Ek Çekirdek, Test ve Denetim Dosyaları
- **Motorlar & Orkestrasyon:** [orchestrator.py](../werrpi/orchestrator.py), [bellard.py](../werrpi/bellard.py), [verifier.py](../werrpi/verifier.py), [build.py](../werrpi/build.py), [werrpi_bellard.cu](../werrpi/native/cuda/werrpi_bellard.cu), [werrpi_bellard.c](../werrpi/native/c/werrpi_bellard.c), [lib.rs](../werrpi/native/rust/src/lib.rs)
- **Testler & Betikler:** [test_werrpi.py](../tests/test_werrpi.py), [independent_audit_6tbit.py](../scripts/independent_audit_6tbit.py), [run_400b_speedtest.py](../scripts/run_400b_speedtest.py), [run_today_records.py](../scripts/run_today_records.py), [seal_werrpi_records.py](../scripts/seal_werrpi_records.py), [benchmark_werrpi_backends.py](../scripts/benchmark_werrpi_backends.py)

---

## 11. Tek Komutla Bağımsız Yeniden Üretim ve Denetim

```powershell
# 1) Tüm birim testlerini çalıştır (21/21):
python -m unittest tests/test_werrpi.py tests/test_werr.py -v

# 2) 5 katmanlı sıfır-güven 6T-bit bağımsız denetimini çalıştır:
python scripts/independent_audit_6tbit.py

# 3) Pi @ 400 Milyar-bit hız ve doğrulama testini tekrarla (~4 dk):
python scripts/run_400b_speedtest.py

# 4) WERR-Log6 @ 6 Trilyon-bit 6-sabit rekorunu tekrarla (~80 dk):
python scripts/run_today_records.py --hex-pos 1500000000000 --chunk-terms 25000000000 --tag 6Tbit
```
