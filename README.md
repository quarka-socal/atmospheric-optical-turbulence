# Atmosferik Optik Türbülans · Atmospheric Optical Turbulence

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3-blue.svg)
![Tests](https://img.shields.io/badge/tests-95%2F95-brightgreen.svg)

**[Türkçe](#türkçe) · [English](#english)**

▶ **Simülatörü çevrimiçi aç / Open the simulator online:**
<https://quarka-socal.github.io/atmospheric-optical-turbulence/>

---

## Türkçe

Türbülanslı atmosferde yatay bir yol boyunca ilerleyen M² > 1 lazer hüzmesinin hedef düzlemindeki
güç yoğunluğunu hesaplayan Python kodu (Rev. 3.2), aynı hesap motorunu tarayıcıda çalıştıran etkileşimli
bir simülatör ve konuyu temelden anlatan teknik belgeler.

Kod; hedef düzlemindeki spot boyutlarını, ortalama güç yoğunluğunu, ışınım çalkantısını (sintilasyon) ve
anlık "sıcak nokta" değerini CW ve PWM sürüş için verir. Ayrıca düzlem ve küresel dalga için koherans
(r0, ρ0), uyarlamalı optik (f_G, τ0, θ0) ve takip (ışın gezinmesi, takipli tepe) parametrelerini hesaplar.

### İçerik

| Dosya | Açıklama |
|---|---|
| [`atmosferik_lazer_yayilimi.py`](atmosferik_lazer_yayilimi.py) | Hesap kodu, Türkçe açıklamalar ve çıktılar |
| [`atmosferik_lazer_yayilimi_EN.py`](atmosferik_lazer_yayilimi_EN.py) | Aynı kod, İngilizce açıklamalar ve çıktılar |
| [`Atmosferik_Lazer_Yayılımı_Simülatörü.html`](Atmosferik_Lazer_Yayılımı_Simülatörü.html) | Tarayıcıda çalışan etkileşimli simülatör (TR/EN arayüz) |
| [`Atmosferik_Lazer_Yayilimi_Kodu_Rev3_2_Teknik_Rehber 3.docx`](Atmosferik_Lazer_Yayilimi_Kodu_Rev3_2_Teknik_Rehber%203.docx) | Kodun teknik rehberi: her adımın fiziği, denklemleri, testleri ve sınırları |
| [`Atmosferik_Optik_Türbülansa_Giriş_ver4.docx`](Atmosferik_Optik_Türbülansa_Giriş_ver4.docx) | Atmosferik optik türbülansa giriş: Reynolds/Richardson, enerji çağlayanı, Cn², sintilasyon, dalga cephesi, AO |
| [`Atmospheric_Laser_Propagation_Code_Rev3_2_Technical_Guide.docx`](Atmospheric_Laser_Propagation_Code_Rev3_2_Technical_Guide.docx) | Teknik rehberin İngilizcesi |
| [`Introduction_to_Atmospheric_Optical_Turbulence_ver4.docx`](Introduction_to_Atmospheric_Optical_Turbulence_ver4.docx) | Giriş belgesinin İngilizcesi |

### Model zinciri

1. **Serbest uzay** — ISO 11146 M² hüzmesi: `W_fs² = W0²·[1 + ((L − z0)/z_R)²]`
2. **Türbülans genişlemesi** — `W_LT² = W_fs² + 1.63·σ_R^(12/5)·2L/k` (Andrews & Phillips 7.45, 16.68)
3. **Nişan titreşimi** — `W_top² = W_LT² + 2·(σ_r·L)²`
4. **Güç** — Beer–Lambert sönümü
5. **Çalkantı** — Kısmi koherent Gauss Schell-modeli (N_S = M⁴); Kolmogorov ve iç/dış ölçekli (l0, L0) modeller
6. **Sıcak nokta** — gamma-gamma dağılımı × nişan hatası; `P(I > I_sıcak) = p`
7. **Koherans ve AO** — dalga yapı fonksiyonu D(ρ) → ρ0, r0 (Fried), f_G (Greenwood), τ0, θ0
8. **Takip (FSM)** — ışın gezinmesi ⟨r_c²⟩, kısa süreli spot ve ideal takipli tepe

Ayrıntılar, varsayımlar ve geçerlilik sınırları kodun başındaki açıklamada ve teknik rehberdedir.

### Kurulum ve kullanım

```bash
pip install -r requirements.txt
```

Varsayılan girdilerle (λ = 455 nm, P0 = 20 W, M² = 2, W0 = 5 mm, Cn² = 10⁻¹⁴ m^(−2/3), 100 m – 6 km) rapor ve grafikler:

```bash
python atmosferik_lazer_yayilimi.py
```

Girdileri dosyanın sonundaki **GİRDİLER** bloğundan değiştirebilir ya da modülü içe aktarabilirsiniz:

```python
import atmosferik_lazer_yayilimi as m
m.main(m.Girdiler(W0=3e-3, z0=-20.0, pwm_D=0.2, pwm_f=2000.0))
```

Grafikler `cikti/` klasörüne kaydedilir; Jupyter'de satır içinde de gösterilir.

### Doğrulama

```bash
python atmosferik_lazer_yayilimi.py --test
```

21 grupta 95 doğrulama testi: bağımsız el hesabı, dalga modeli limitleri, boyut analizi (ölçekleme),
Monte Carlo karşılaştırmaları, kitaptaki özel durumlar ve yüksek duyarlıklı `mpmath` integralleriyle
karşılaştırmalar. Python 3.12, NumPy 2.5, SciPy 1.18 ile her iki sürümde **95/95 geçti**.

### Simülatör

Çevrimiçi: **<https://quarka-socal.github.io/atmospheric-optical-turbulence/>** — ya da
`Atmosferik_Lazer_Yayılımı_Simülatörü.html` dosyasını indirip tarayıcıda açın. Python kodunun hesap
motorunun tarayıcıdaki birebir karşılığıdır: menzil boyunca güç yoğunluğu ve çalkantı, hedef düzleminde anlık
ışınım canlandırması ve eğrilerin arkasındaki fizik. Arayüz Türkçe ve İngilizce kullanılabilir. D3 ve yazı
tiplerini internetten yüklediği için ilk açılışta bağlantı gerekir.

### Kaynaklar

- L. C. Andrews, R. L. Phillips, *Laser Beam Propagation through Random Media*, 2nd ed., SPIE Press, 2005.
- A. A. Farid, S. Hranilovic, "Outage capacity optimization for free-space optical links with pointing errors", *J. Lightwave Technol.* 25(7), 2007.
- D. L. Fried, "Optical resolution through a randomly inhomogeneous medium for very long and very short exposures", *J. Opt. Soc. Am.* 56(10), 1966.
- D. P. Greenwood, "Bandwidth specification for adaptive optics systems", *J. Opt. Soc. Am.* 67(3), 1977.
- ISO 11146: Lasers and laser-related equipment — beam widths, divergence angles and beam propagation ratios.

### Lisans

[MIT](LICENSE)

---

## English

Python code (Rev. 3.2) that computes the target-plane power density of an M² > 1 laser beam propagating on a
horizontal path through atmospheric turbulence, an interactive browser simulator built on the same calculation
engine, and technical documents that explain the subject from the ground up.

For CW and PWM drive, the code gives the target-plane spot sizes, the mean power density, the irradiance
scintillation and the instantaneous "hot-spot" value. It also computes the coherence (r0, ρ0) and adaptive
optics (f_G, τ0, θ0) parameters for plane and spherical waves, and the tracking parameters (beam wander,
tracked peak).

### Contents

| File | Description |
|---|---|
| [`atmosferik_lazer_yayilimi.py`](atmosferik_lazer_yayilimi.py) | Calculation code, Turkish comments and output |
| [`atmosferik_lazer_yayilimi_EN.py`](atmosferik_lazer_yayilimi_EN.py) | Same code, English comments and output |
| [`Atmosferik_Lazer_Yayılımı_Simülatörü.html`](Atmosferik_Lazer_Yayılımı_Simülatörü.html) | Interactive in-browser simulator (Turkish/English UI) |
| [`Atmospheric_Laser_Propagation_Code_Rev3_2_Technical_Guide.docx`](Atmospheric_Laser_Propagation_Code_Rev3_2_Technical_Guide.docx) | Technical guide to the code: physics, equations, tests and limits of each step |
| [`Introduction_to_Atmospheric_Optical_Turbulence_ver4.docx`](Introduction_to_Atmospheric_Optical_Turbulence_ver4.docx) | Introduction to atmospheric optical turbulence: Reynolds/Richardson, energy cascade, Cn², scintillation, wavefront, AO |
| [`Atmosferik_Lazer_Yayilimi_Kodu_Rev3_2_Teknik_Rehber 3.docx`](Atmosferik_Lazer_Yayilimi_Kodu_Rev3_2_Teknik_Rehber%203.docx) | Turkish version of the technical guide |
| [`Atmosferik_Optik_Türbülansa_Giriş_ver4.docx`](Atmosferik_Optik_Türbülansa_Giriş_ver4.docx) | Turkish version of the introduction |

### Model chain

1. **Free space** — ISO 11146 M² beam: `W_fs² = W0²·[1 + ((L − z0)/z_R)²]`
2. **Turbulence spreading** — `W_LT² = W_fs² + 1.63·σ_R^(12/5)·2L/k` (Andrews & Phillips 7.45, 16.68)
3. **Pointing jitter** — `W_top² = W_LT² + 2·(σ_r·L)²`
4. **Power** — Beer–Lambert attenuation
5. **Scintillation** — partially coherent Gaussian Schell-model (N_S = M⁴); Kolmogorov and inner/outer-scale (l0, L0) models
6. **Hot spot** — gamma-gamma distribution × pointing error; `P(I > I_hot) = p`
7. **Coherence and AO** — wave structure function D(ρ) → ρ0, r0 (Fried), f_G (Greenwood), τ0, θ0
8. **Tracking (FSM)** — beam wander ⟨r_c²⟩, short-term spot and ideally tracked peak

Details, assumptions and validity limits are in the header of the code and in the technical guide.

### Installation and usage

```bash
pip install -r requirements.txt
```

Report and plots with the default inputs (λ = 455 nm, P0 = 20 W, M² = 2, W0 = 5 mm, Cn² = 10⁻¹⁴ m^(−2/3), 100 m – 6 km):

```bash
python atmosferik_lazer_yayilimi_EN.py
```

Change the inputs in the **INPUTS** block at the end of the file, or import the module:

```python
import atmosferik_lazer_yayilimi_EN as m
m.main(m.Girdiler(W0=3e-3, z0=-20.0, pwm_D=0.2, pwm_f=2000.0))
```

The identifiers (`Girdiler`, `hesapla`, …) are Turkish in both versions; only the comments and the printed
output differ. Plots are saved to the `cikti/` folder and are also shown inline in Jupyter.

### Verification

```bash
python atmosferik_lazer_yayilimi_EN.py --test
```

95 verification tests in 21 groups: an independent hand calculation, wave-model limits, dimensional analysis
(scaling), Monte Carlo comparisons, special cases from the book and comparisons with high-precision `mpmath`
integrals. With Python 3.12, NumPy 2.5 and SciPy 1.18, **95/95 pass** in both versions.

### Simulator

Online: **<https://quarka-socal.github.io/atmospheric-optical-turbulence/>** — or download
`Atmosferik_Lazer_Yayılımı_Simülatörü.html` and open it in a browser. It is a one-to-one browser port of the Python
calculation engine: power density and scintillation along the range, an animation of the instantaneous
irradiance in the target plane, and the physics behind the curves. The UI is available in Turkish and English.
It loads D3 and web fonts from the internet, so the first load needs a connection.

### References

- L. C. Andrews, R. L. Phillips, *Laser Beam Propagation through Random Media*, 2nd ed., SPIE Press, 2005.
- A. A. Farid, S. Hranilovic, "Outage capacity optimization for free-space optical links with pointing errors", *J. Lightwave Technol.* 25(7), 2007.
- D. L. Fried, "Optical resolution through a randomly inhomogeneous medium for very long and very short exposures", *J. Opt. Soc. Am.* 56(10), 1966.
- D. P. Greenwood, "Bandwidth specification for adaptive optics systems", *J. Opt. Soc. Am.* 67(3), 1977.
- ISO 11146: Lasers and laser-related equipment — beam widths, divergence angles and beam propagation ratios.

### License

[MIT](LICENSE)
