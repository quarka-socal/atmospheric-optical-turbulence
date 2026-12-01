# -*- coding: utf-8 -*-
"""
Atmosferik Lazer Yayılımı — Hedef Düzleminde Güç Yoğunluğu Analizi (Rev. 3.2)
==============================================================================

AMAÇ
    Yatay ve homojen türbülanslı bir yolda, M² > 1 bir lazer hüzmesinin hedef
    düzlemindeki spot boyutlarını, ortalama güç yoğunluğunu, ışınım çalkantısını
    ve anlık "sıcak nokta" değerini CW ve PWM sürüş için hesaplar. Ayrıca düzlem ve
    küresel dalga için koherans (r0, ρ0), uyarlamalı optik (f_G, τ0, θ0) ve takip
    (ışın gezinmesi, takipli tepe) parametrelerini verir.

KAYNAKLAR (denklem numaraları "bölüm.denklem" biçimindedir)
    [AP]  L. C. Andrews, R. L. Phillips, "Laser Beam Propagation through Random
          Media", 2nd ed., SPIE Press, 2005.
    [FH]  A. A. Farid, S. Hranilovic, "Outage capacity optimization for free-space
          optical links with pointing errors", J. Lightwave Technol. 25(7), 2007.
    [FR]  D. L. Fried, "Optical resolution through a randomly inhomogeneous medium for
          very long and very short exposures", J. Opt. Soc. Am. 56(10), 1966.
    [GW]  D. P. Greenwood, "Bandwidth specification for adaptive optics systems",
          J. Opt. Soc. Am. 67(3), 1977.
    [ISO] ISO 11146: ikinci-moment (D4σ) hüzme yarıçapı ve M².

MODEL ZİNCİRİ (her adımın ayrıntısı ilgili fonksiyonda)
    1. Serbest uzay : W_fs² = W0²·[1 + ((L − z0)/z_R)²],  z_R = π·W0²/(M²·λ)       [ISO]
    2. Türbülans    : W_LT² = W_fs² + W_turb²,  W_turb² = 1.63·σ_R^(12/5)·2L/k       [AP 7.45, 16.68]
    3. Titreşim     : W_top² = W_LT² + 2·(σ_r·L)²    (σ_r: radyal toplam RMS)       [Gauss evrişimi]
    4. Güç          : P = P0·T_1km^(L/1000)                                         [Beer–Lambert]
    5. Çalkantı     : GSM etkin parametreleri (N_S = M⁴)                            [AP 16.61–16.62]
                      Kolmogorov: σ_B² (kesin ₂F₁) → log-varyanslar                 [AP 16.64–16.65]
                      İç/dış ölçek: σ_G² kesin integral, değiştirilmiş spektrum     [AP 8.17, 3.22]
                                    + büyük/küçük ölçek, Θ→Θ_ed, Λ→Λ_ed             [AP 9.106–9.112]
                      Geçerlilik  : alıcı düzleminde 1−c ≤ Θ_ed ≤ c, Λ_ed ≤ c·M², c = 1.207; aksi NaN [Vars. 7]
    6. Sıcak nokta  : I = I_LT,0 · h_p · h_a ;  h_a ~ gamma-gamma(α, β)             [AP 9.134–9.138]
                      h_p = exp(−2r²/W_LT²),  r ~ Rayleigh                          [FH]
                      radyal bileşen: α(r) = 1/(1/α + σ²_I,r(r))                    [AP 9.88, 9.113, 12.80]
                      I_sıcak: P(I > I_sıcak) = p
    7. Koherans, AO : dalga yapı fonksiyonu D(ρ), düzlem/küresel, iç ölçek dahil     [AP 6.58, 6.67; Ek III]
                      ρ0: D(ρ0) = 2,  r0: D(r0) = 6.88 rad²                          [AP s. 193; FR]
                      f_G = 0.427·V/r0,  τ0 = 0.314·r0/V,  θ0 = 0.314·r0,sp/L         [GW; AP 14.37–14.39]
    8. Takip (FSM)  : ⟨r_c²⟩ tüm rejimler (üst) ve kırınımlı tam filtre (alt)        [AP 7.62–7.63]
                      W_ST² = W_LT² − ⟨r_c²⟩,  I_ST = 2P/(π·W_ST²)                    [AP 6.87]

BİRİM ANALİZİ (içeride tamamen SI: m, W, s, rad; raporda cm ve W/cm²)
    k       = 2π/λ                        [m⁻¹]
    σ_R²    = 1.23·Cn²·k^(7/6)·L^(11/6)   [m^(−2/3)]·[m^(−7/6)]·[m^(11/6)] = [1]
    z_R     = π·W0²/(M²·λ)                [m²]/[m] = [m]
    W_turb² = 1.63·σ_R^(12/5)·2L/k        [1]·[m]/[m⁻¹] = [m²]
    Λ0      = 2L/(k·W²)                   [m]/([m⁻¹]·[m²]) = [1]
    Q_l     = 10.89·L/(k·l0²),  Q0 = 64π²·L/(k·L0²)            [1]
    β_p     = W_LT²/(2·σ_r²·L²)           [m²]/([rad²]·[m²]) = [1]
    I       = 2P/(π·W²)                   [W]/[m²]  (raporda ×1e-4 → W/cm²)
    τ_c     = ρ/V                         [m]/[m/s] = [s];   H = I·t_on  [J/m²]
    D(ρ)    = 8π²k²L·∫κ·Φn·[1 − J0] dκ    [m⁻²]·[m]·([m⁻¹]·[m³]·[m⁻¹]) = [1] (rad²)
    f_G     = 0.427·V/r0                  [m/s]/[m] = [s⁻¹];   τ0 = 0.314·r0/V  [s];   θ0 = 0.314·r0/L  [rad]
    ⟨r_c²⟩  = 7.25·Cn²·L³·W^(−1/3)        [m^(−2/3)]·[m³]·[m^(−1/3)] = [m²]
    Programatik kontrol: dogrulama_testleri() içindeki "boyut ölçekleme" testi.

KULLANIM
    1) Girdileri dosyanın sonundaki "GİRDİLER" bloğunda değiştirip çalıştırın:
           python atmosferik_lazer_yayilimi.py        (Jupyter'de: %run atmosferik_lazer_yayilimi.py)
    2) Ya da içe aktarıp girdileri doğrudan verin:
           import atmosferik_lazer_yayilimi as m
           m.main(m.Girdiler(W0=3e-3, z0=-20.0, pwm_D=0.2, pwm_f=2000.0))
       Not: Girdiler.W0 = ... gibi SINIF özniteliği atamaları etkisizdir (dataclass varsayılanları
       tanımda sabitlenir); her zaman yeni bir Girdiler(...) nesnesi oluşturun. Dosyayı düzenledikten
       sonra Jupyter'de import önbelleği için importlib.reload(m) gerekir.
    python atmosferik_lazer_yayilimi.py --test   → doğrulama testleri (sabit referans girdilerle)

SÜRÜM NOTU — Rev. 3.2 (sayısal sağlamlık; model, formüller ve varsayımlar Rev. 3.1 ile aynı)
    Rev. 3.1'de iki yakın sayının farkı olarak hesaplanan dört nicelik iptalsiz biçimlerle yazıldı; sıcak nokta
    gruplamasına bir sınama eklendi:
    • isin_gezinmesi: W^(−1/3) − (W² + κ0⁻²)^(−1/6) farkı, hüzme dış ölçekten çok büyükken basamak kaybediyordu;
      hüzme yol boyunca bin kattan fazla büyüdüğünde de QUADPACK ekstrapolasyonu bozuluyordu (integral negatif çıkıp
      "math domain error"). Artık iptalsiz çekirdek; QUADPACK yakınsamazsa s = 1 − ξ değişkeninde ölçek kırılma
      noktalı yedek yol (test 17).
    • yapi_fonksiyonu: 1 − ₁F₁(s; 1; −x) küçük x'te → bir_eksi_hyp1f1 (Rev. 3.1'deki IntegrationWarning; test 18).
    • sigma_G2_kesin: p^(−s) − Re((p + ia)^(−s)) farkı Q_l ≪ 1'de (test 19).
    • log_varyanslar_ic_dis_olcek: σ²_lnX = F(η_X) − F(η_X·Q0/(η_X + Q0)) farkı Q0 ≫ η_X'te (test 19).
    • sicak_nokta_carpani: ln h_p < −4 hücrelerini tek α grubunda toplayan kısayola sınama eklendi. Titreşim hüzmeden
      çok büyük ve p büyükken (kabaca β_p ≲ p; ör. p = 10⁻²'de β_p ≲ 0.006) nicelik bu gruba düşüyor ve q %98'e kadar
      düşük (temkinsiz yönde) çıkıyordu. Artık tek grubun niceliğe katkısının üst sınırı p'nin 10⁻⁴'ünü aşarsa hesap
      tek grupsuz yinelenir (test 21). 240 rastgele parametre kümesinde (β_p 10⁻³–300, p 10⁻²–10⁻⁶) hata
      −%88 … +%2.3'ten −%1.7 … +%2.1'e indi; kümelerin 220'sinde sınama geçer ve sonuç bit düzeyinde aynıdır.
    Ayrıca hesapla(), sıcak nokta niceliği FFT ızgarasının dışına düştüğünde artık durmaz: o modelin sıcak noktası
    NaN olur ve uyarı verilir (geçerlilik kutusu dışındaki gibi; test 20). Rev. 3.1'de bu RuntimeError main()'in bütün
    raporunu ve grafiklerini durduruyordu; 2 400 rastgele çağrının 12'sinde oldu. Koşul yaklaşık β_p ≲ p/30'dur:
    titreşim hüzmeden o kadar büyüktür ki hüzme nişan noktasına nadiren düşer ve q pratikte sıfırdır (< e⁻³⁰).
    Etkisi — 800 rastgele girdi kümesi, 2 400 hesapla() çağrısı (λ 0.3–12 µm, M² 1–100, W0 0.1–200 mm,
    Cn² 0 ve 10⁻²⁰–10⁻⁹, L 1 m–50 km); hakem 50 basamaklı mpmath integrali:
      ⟨r_c²⟩       Rev. 3.1, 81 çağrıda yanlıştı: 75'inde göreli hata > 10⁻⁸ (11'inde %25–93), 6'sında integral negatif
                   çıktığından hesap "math domain error" ile durdu. Rev. 3.2'nin hatası ≤ 9·10⁻¹².
      IntegrationWarning sayısı 376 → 0.
      σ²_lnX, σ_G², ρ0/r0: en çok 6·10⁻⁵, 10⁻⁸, 1.3·10⁻¹⁰ göreli düzeltme; büyükleri yalnız σ²_lnX ≲ 10⁻⁶ olan çok
                   zayıf dalgalanmada (pratik etkisi yok).
      Sıcak nokta  16 çağrıda (32 değer; β_p 0.0004–0.45, p 0.001–0.3) tek grup sınaması ikinci geçişe gitti ve q
                   10⁻⁴'ten fazla değişti. Hepsi düzeltmedir: gruplamasız yarı-analitik niceliğe göre Rev. 3.1'in hatası
                   en çok −%82, Rev. 3.2'ninki ≤ %0.4. Öteki q değişimleri ≤ 6·10⁻⁵'tir; σ_X²'deki küçük düzeltmeler
                   radyal grup sınırını kaydırabilir ve bu, algoritmanın kendi basamak genliği içindedir. Rev. 3.1'in
                   RuntimeError ile durduğu 12 çağrı artık NaN ve uyarıyla tamamlanır.
      Öteki bütün çıktılar bit düzeyinde aynıdır. Varsayılan girdilerin, PWM örneğinin ve W0 = 1 mm, Cn² = 10⁻¹² ile
      iki senaryonun yazdırılan tabloları (1 015 hücre) karakter karakter aynıdır. Hesap süresi olağan girdilerde
      değişmedi; ikinci geçiş yalnız β_p ≪ 1 bölgesinde çalışır ve orada sıcak nokta hesabı 2–3 kat uzar.
    sicak_nokta_carpani'nın doğruluk notu ölçülen değerlerle düzeltildi; radyal grup oranı SICAK_GRUP_ORANI sabitine
    taşındı (değer aynı, 1.10).
"""

import math
import os
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy import integrate, optimize
from scipy.special import gammainc, hyp1f1, hyp2f1, polygamma


VARSAYIMLAR = """\
 1. Yol yatay; Cn², l0, L0 ve dik rüzgâr yol boyunca sabit (homojen, izotrop türbülans).
 2. Hüzme dairesel (M²x = M²y). W0, z0 ve M² kolimatör ÇIKIŞ hüzmesinin ISO 11146 (D4σ)
    ölçümleridir; P0 çıkışta ölçülen CW gücüdür. Açıklık kırpması bu ölçümlerin içindedir.
 3. Hedefte Gauss profil kabul edilir; tepe = 2P/(πW²). M² profil şeklini tek başına
    belirlemez (ör. LG01 halkası M² = 2 ama ekseni boştur); profil ölçümüyle teyit edilmeli.
 4. M² > 1 hüzme, kısmi koherent Gaussian Schell-model (N_S = M⁴) ile temsil edilir. Bu temsil ve çalkantıdaki
    kaynak açıklık ortalaması yalnız "yavaş dedektör" koşulunda geçerlidir: kaynak koherens süresi ≪ algılama/etki
    süresi ≪ atmosferik süre (AP s. 680). M² > 1 birbirine koherent olmayan modlardan (çok modlu / çok yayıcılı
    kaynak) gelmelidir; statik aberasyondan gelen M² > 1 koherenttir. Koherent varsayıma (N_S = 1) göre σ_I² farkı
    varsayılan senaryoda ≥ 1 km'de < %4, 100–500 m'de %14–56'dır (bagimsiz_dogrulama.py C1).
 5. Spot genişlemesi Gauss yaklaşımıyla (AP 7.45, Kolmogorov) hesaplanır; l0 ve L0'ın spot boyutuna etkisi ihmal
    edilir. EHF tam integraline (AP 7.38, değiştirilmiş spektrum) göre ikisinin birlikte tepe yoğunluğa etkisi
    varsayılan senaryoda −%5…+%3'tür (test 10, bagimsiz_dogrulama.py B); farklı girdilerde kontrol edilmeli.
 6. İç ölçekli çalkantı modeli (AP 9.106–9.112) koherent hüzme için verilmiştir; burada Θ_ed, Λ_ed ile biçimsel olarak
    GSM'e uzatılmıştır (kitapta açıkça yok). Zayıf dalgalanma bileşeni σ_G², AP (9.104) yaklaşığı yerine AP (8.17)
    integralinden değiştirilmiş spektrumla (AP 3.22, κ0 = 0) kesin hesaplanır; (9.104), Λ ≳ 0.5 ve Q_l ≲ 10'da %13 ile
    7 kat sapar. Model, l0 → 0 ve L0 → ∞ sınırında Kolmogorov'a yakınsamaz. Güçlü dalgalanmada η_X'teki σ_R²·Q_l^(1/6)
    terimi σ²_lnX'i sıfıra götürür (ρ0,pl/l0 > 1.5–2 ise Kolmogorov referanstır). Zayıf dalgalanmada σ²_lnX hüzmeyi
    yalnız Θ ile tanıdığından (σ_G², Λ'ya da bağlı) σ_I² birinci mertebe değer σ_G²'ye inmez: varsayılan senaryoda
    50–500 m'de σ_I²/σ_G² = 1.27–1.71; l0 = 1 µm, L0 = 10⁸ m alınsa bile 100 m'de Kolmogorov sonucundan %27 yüksektir.
    Bu rejimde referans σ_G²'dir. Kolmogorov ve l0,L0 sonuçları birlikte, bir belirsizlik aralığı olarak verilir.
 7. Çalkantı modelleri kolime veya ıraksak hüzmeler için doğrulanmıştır (AP s. 356). Ölçüt her
    menzilde alıcı düzleminde uygulanır: X = Θ_ed, Y = Λ_ed/M². Belirli bir hüzme için nokta
    (X − ½)² + (Y − s/2)² = (1 + s²)/4 çemberinde ilerler, s = z0/z_R (test 11).
    – X² + Y² ≤ X (kolime/ıraksak diski, s ≤ 0): doğrulanmış bölge.
    – Disk dışı ama 1 − c ≤ X ≤ c, Y ≤ c kutusu içi, c = (1 + √2)/2 ≈ 1.207: kitaptaki "başlangıç
      çapı çok büyük olmayan yakınsak hüzme" bölgesinin (s ≤ 1) sınır kutusu; ekstrapolasyonla
      hesaplanır ve uyarı verilir. Kutuda (9.97) ile (9.109)'daki tabanlar pozitiftir.
    – Kutu dışı: çalkantı ve sıcak nokta NaN; ortalama güç yoğunlukları hesaplanmaya devam eder.
 8. Platform titreşimi izotrop Gauss dağılımlı (σ_r radyal toplam RMS) ve türbülanstan
    bağımsızdır. Baskın bir mekanik rezonans varsa dağılım Gauss değildir (~%20 sapma).
 9. Sıcak nokta: açık durumda, nişan noktasında ANLIK (donmuş türbülans) şiddetin p olasılıkla
    aşıldığı değer; τ_c'den uzun ortalama pencerelerinde gerçek değer daha düşüktür (üst sınır).
    Titreşimle kayan hüzmede eksen dışı (radyal) çalkantı, AP (12.80)'deki gibi büyük ölçekli
    varyansa eklenir: α(r) = 1/(1/α + σ²_I,r), σ²_I,r = 4.42·σ_R²·Λ_e^(5/6)·r²/W_LT² (AP 9.88; l0,L0
    modelinde AP 9.113 dış ölçek çarpanıyla), Λ_e = 2L/(k·W_LT²). Kitap formülü r < W_LT için
    verir; ötesine uzatılır. Tablodaki τ_c = min(ρ0, √(L/k))/V küçük ölçeklidir; büyük ölçekli
    dalgalanmaların süresi max(√(L/k), L/(kρ0))/V: ρ0 < √(L/k) iken τ_c'nin (√(L/k)/ρ0)² katı (varsayılanda
    6 km'de ~17 ms), değilse τ_c'ye eşit. p/τ_c aşılma hızı için yalnızca mertebe tahminidir; beklenen
    sıçrama sayısı AP (11.37)–(11.38) ile quasi-frekans ν0'ı gerektirir (bu kodda hesaplanmaz).
10. PWM'de açık-durum gücü CW gücüne eşittir (sürücü CW akımını aşmaz); zaman ortalaması D ile ölçeklenir. Darbe
    başına enerji yoğunluğu: ortalama H_darbe = ⟨I⟩·t_on; p olasılıkla (binde bir darbe) aşılan H_sıcak = I_sıcak·t_on.
    İkincisi t_on ≤ τ_c'de (darbe süresince donmuş türbülans ve titreşim) kesindir; t_on > τ_c'de darbe içindeki
    küçük ölçekli dalgalanmalar kısmen ortalandığından üst sınırdır (tabloda * ile işaretlenir).
11. Isıl çiçeklenme ve doğrusal olmayan etkiler modellenmez (düşük güç varsayımı; yüksek güçte ayrıca değerlendirilmeli);
    geçirgenlik, lazer hattında tek dalga boyu içindir (bant ortalaması değil).
12. Koherans ve AO parametreleri dalga yapı fonksiyonundan hesaplanır: ρ0 için D = 2 (AP s. 193),
    Fried r0 için D = 6.88 rad² (Fried 1966). Spektrum, çalkantıdakiyle aynı değiştirilmiş spektrumdur
    (iç ölçek ve Hill tümseği dahil); L0 = ∞ alınır (r0'ın standart tanımı). Kolmogorov biçimi
    [(0.423 | 0.159)·Cn²k²L]^(−3/5) varsayılan senaryoda r0'ı %2–7 büyük verir; kitabın (6.64) iç ölçek
    biçimi başka bir spektrumdandır (von Kármán, κm = 5.92/l0). f_G = 0.427·V/r0, τ0 = 0.314·r0/V ve
    θ0 = 0.314·r0,sp/L Kolmogorov bağıntılarıdır; V yol boyunca sabittir (hareketli hedef veya platformda
    V(z) ile integral gerekir). Yatay yolda hedefteki nokta kaynaktan (beacon) vericiye dönen dalga küreseldir:
    AO/FSM için küresel değerler geçerlidir, düzlem dalga referans olarak verilir.
13. Işın gezinmesi AP (7.63) ile (üst değer) ve filtreye serbest uzay kırınımı eklenerek (alt değer; AP 7.62
    ilk satırı, GSM için N_S = M⁴) hesaplanır; kitap kırınım terimini atar (s. 203), bu da uzak alanda
    gezinmeyi abartır. κ0 = 2π/L0 (AP 6.90). Takipli tepe I_ST ideal takip içindir (türbülans gezinmesi ve
    platform titreşimi tamamen giderilmiş); takip için hedeften geri besleme gerekir ve eğim takibinin bant
    genişliği Greenwood değil Tyler frekansıyla boyutlandırılır.
"""


# =============================================================================
# 0. GİRDİLER VE DOĞRULAMA
# =============================================================================
@dataclass
class Girdiler:
    # --- Kaynak (kolimatör çıkışında ölçülen) ---
    dalga_boyu: float = 455e-9   # λ [m]
    P0: float = 20.0             # CW çıkış gücü [W] (D = 1'de ölçülen ortalama güç)
    M2: float = 2.0              # hüzme kalite faktörü [-] (ölçülen, x = y)
    W0: float = 5e-3             # bel yarıçapı, D4σ/2 [m]   ← YER TUTUCU: M² raporundan girin
    z0: float = 0.0              # bel konumu, çıkışa göre, yayılım yönünde + [m] ← YER TUTUCU
    # --- Sürüş ---
    pwm_D: float = 1.0           # doluluk oranı [0–1]; CW'de 1
    pwm_f: float = 0.0           # PWM frekansı [Hz], 0–2000; 0 = CW
    # --- Atmosfer ---
    Cn2: float = 1e-14           # kırılma indisi yapı parametresi [m^(−2/3)]
    l0: float = 5e-3             # iç ölçek [m]
    L0: float = 10.0             # dış ölçek [m]
    V_dik: float = 5.0           # hüzmeye dik rüzgâr hızı [m/s]
    T_1km: float = 0.85          # 1 km yol için tek dalga boylu geçirgenlik (MODTRAN) [-]
    # --- Platform ---
    sigma_jit: float = 50e-6     # yönlendirme titreşimi, radyal toplam RMS [rad]
    # --- İstatistik ---
    p_asim: float = 1e-3         # sıcak nokta aşılma olasılığı [-]
    # --- Çıktı ---
    mesafeler: tuple = (100, 1000, 2000, 3000, 4000, 5000, 6000)   # tablo menzilleri [m]


def girdileri_dogrula(g):
    """Fiziksel olarak anlamsız girdileri hesaplamadan önce reddeder."""
    kurallar = [
        (g.dalga_boyu > 0, "λ > 0 olmalı"),
        (g.P0 > 0, "P0 > 0 olmalı"),
        (g.M2 >= 1, "M² ≥ 1 olmalı (fiziksel alt sınır)"),
        (g.W0 > 0, "W0 > 0 olmalı"),
        (0 <= g.pwm_D <= 1, "0 ≤ D ≤ 1 olmalı"),
        (0 <= g.pwm_f <= 2000, "0 ≤ f ≤ 2000 Hz olmalı"),
        (g.pwm_f > 0 or g.pwm_D == 1, "CW modunda (f = 0) D = 1 olmalı"),
        (g.Cn2 >= 0, "Cn² ≥ 0 olmalı"),
        (0 < g.l0 < g.L0, "0 < l0 < L0 olmalı"),
        (g.V_dik > 0, "V_dik > 0 olmalı"),
        (0 < g.T_1km <= 1, "0 < T_1km ≤ 1 olmalı"),
        (g.sigma_jit >= 0, "σ_jit ≥ 0 olmalı"),
        (0 < g.p_asim < 0.5, "0 < p < 0.5 olmalı"),
        (len(g.mesafeler) > 0 and min(g.mesafeler) > 0, "mesafeler boş olmamalı ve > 0 olmalı"),
    ]
    for kosul, mesaj in kurallar:
        if not kosul:
            raise ValueError(mesaj)


# =============================================================================
# 1. SABİTLER VE SERBEST UZAY (M²)
# =============================================================================
def dalga_sayisi(g):
    """Fiziksel dalga sayısı k = 2π/λ [m⁻¹]. Türbülans hesaplarının tamamı bununla yapılır."""
    return 2 * math.pi / g.dalga_boyu


def rayleigh_menzili(g):
    """M² hüzmesinin Rayleigh menzili z_R = π·W0²/(M²·λ) [m]."""
    return math.pi * g.W0**2 / (g.M2 * g.dalga_boyu)


def serbest_uzay_yaricapi2(L, g):
    """Serbest uzay ikinci-moment yarıçapının karesi [m²] (ISO 11146):
        W_fs² = W0²·[1 + ((L − z0)/z_R)²]
    Her M² hüzmesi için kesindir; yalnızca kırınımı (serbest uzayı) tanımlar."""
    return g.W0**2 * (1 + ((L - g.z0) / rayleigh_menzili(g))**2)


# =============================================================================
# 2. TÜRBÜLANS ŞİDDETİ VE SPOT GENİŞLEMESİ
# =============================================================================
def rytov_varyansi(L, g):
    """Düzlem dalga Rytov varyansı σ_R² = 1.23·Cn²·k^(7/6)·L^(11/6) [boyutsuz] (AP 8.20)."""
    return 1.23 * g.Cn2 * dalga_sayisi(g)**(7 / 6) * L**(11 / 6)


def turbulans_genislemesi2(L, g):
    """Türbülansın uzun süreli spot yarıçapına eklediği terim [m²] (AP 7.45, 16.68):
        W_turb² = 1.63·σ_R^(12/5)·(2L/k)
    Genişletilmiş Huygens-Fresnel çerçevesinde ortalama ışınım, serbest uzay ışınımının
    türbülans PSF'siyle evrişimidir; bu terim hüzmenin boyutundan, odağından ve
    koherensinden bağımsızdır. Kitap (s. 238) formülün "hemen her türbülans koşulunda"
    kullanılabileceğini belirtir. M² buraya girmez; fiziksel k kullanılır."""
    return 1.63 * rytov_varyansi(L, g)**1.2 * 2 * L / dalga_sayisi(g)


# =============================================================================
# 3. ÇALKANTI (IŞINIM DALGALANMALARI)
# =============================================================================
def cikis_parametreleri(L, g):
    """Çıkış düzlemi (z = 0) hüzme parametreleri, FİZİKSEL k ile (AP Bölüm 4; GSM için 16.61):
        W_c² = W0²·[1 + (z0/z_R)²],   Θ0 = 1 − L/F0,   F0 = z0 + z_R²/z0,   Λ0 = 2L/(k·W_c²)
    W_c: çıkıştaki yarıçap; F0: çıkıştaki faz eğriliği (kitap işareti: F0 > 0 yakınsak;
    z0 = 0'da F0 = ∞, Θ0 = 1). Dönüş: (W_c², Θ0, Λ0)."""
    zR = rayleigh_menzili(g)
    Wc2 = g.W0**2 * (1 + (g.z0 / zR)**2)
    Theta0 = 1.0 if g.z0 == 0 else 1 - L / (g.z0 + zR**2 / g.z0)
    return Wc2, Theta0, 2 * L / (dalga_sayisi(g) * Wc2)


def gsm_etkin_parametreler(L, g):
    """Kısmi koherent (Gaussian Schell-model) hüzmenin çalkantı için etkin parametreleri
    (AP 16.61–16.62), N_S = (M²)² eşlemesiyle:
        Θ_ed = Θ0 / (Θ0² + N_S·Λ0²),   Λ_ed = N_S·Λ0 / (Θ0² + N_S·Λ0²)
    Θ0 ve Λ0 çıkış düzleminde (cikis_parametreleri). Üçüncü dönüş değeri W_c²·(Θ0² + N_S·Λ0²)
    olup ISO serbest uzay yarıçapının karesine eşit olmalıdır (tutarlılık testi)."""
    Wc2, Theta0, Lambda0 = cikis_parametreleri(L, g)
    NS = g.M2**2
    payda = Theta0**2 + NS * Lambda0**2
    return Theta0 / payda, NS * Lambda0 / payda, Wc2 * payda


C_ALAN = (1 + math.sqrt(2)) / 2      # ≈ 1.2071: s = z0/z_R ≤ 1 bölgesinin sınır kutusu (Varsayım 7)


def calkanti_alani(Theta, Lambda, M2):
    """Alıcı düzlemi etkin parametrelerinin çalkantı modelleri bakımından durumu (Varsayım 7).
    X = Θ_ed, Y = Λ_ed/M². Belirli bir hüzme için (X, Y), s = z0/z_R olmak üzere
        X² + Y² − X − s·Y = 0     (merkez (½, s/2), yarıçap √(1+s²)/2; M²'den bağımsız)
    çemberinde ilerler (test 11). Dolayısıyla:
        "dogrulanmis"    : X² + Y² ≤ X  ⇔ s ≤ 0 (kolime/ıraksak; AP s. 356)
        "ekstrapolasyon" : disk dışı, 1 − c ≤ X ≤ c ve Y ≤ c (c = (1+√2)/2): s ≤ 1 bölgesinin sınır
                           kutusu; (9.97) ve (9.109) tabanları pozitif kalır (1 + 2.20·Θ̄ ≥ 0.54)
        "disinda"        : kutu dışı → çalkantı ve sıcak nokta hesaplanmaz"""
    X, Y = Theta, Lambda / M2
    if X * X + Y * Y <= X + 1e-12:
        return "dogrulanmis"
    if 1 - C_ALAN <= X <= C_ALAN and Y <= C_ALAN:
        return "ekstrapolasyon"
    return "disinda"


def huzme_rytov_varyansi(Theta, Lambda, sR2):
    """Gaussian hüzme için zayıf dalgalanma boylamsal çalkantısı, kesin biçim (AP 8.19, 16.64):
        σ_B² = 3.86·σ_R²·{ Re[ i^(5/6)·₂F₁(−5/6, 11/6; 17/6; Θ̄ + iΛ) ] − (11/16)·Λ^(5/6) },
        Θ̄ = 1 − Θ
    Sınırlar: düzlem dalga (Θ = 1, Λ = 0) → σ_R²;  küresel dalga (Θ = Λ = 0) → 0.40·σ_R².
    Kesin biçim yakınsak hüzmelerde de geçerlidir; cebirsel yaklaşık (AP 8.23, üs +5/12)
    yalnızca testlerde çapraz kontrol olarak kullanılır."""
    F = hyp2f1(-5 / 6, 11 / 6, 17 / 6, complex(1 - Theta, Lambda))
    return 3.86 * sR2 * ((1j**(5 / 6) * F).real - 11 / 16 * Lambda**(5 / 6))


def log_varyanslar_kolmogorov(sB2, Theta):
    """Büyük (X) ve küçük (Y) ölçekli log-ışınım varyansları, tüm rejimler, l0 = 0, L0 = ∞
    (AP 9.97, 9.101; kısmi koherent hüzme için 16.65):
        σ²_lnX = 0.49·σ_B² / [1 + 0.56·(1 + Θ)·σ_B^(12/5)]^(7/6)
        σ²_lnY = 0.51·σ_B² / [1 + 0.69·σ_B^(12/5)]^(5/6)"""
    sB_125 = sB2**1.2
    lnX = 0.49 * sB2 / (1 + 0.56 * (1 + Theta) * sB_125)**(7 / 6)
    lnY = 0.51 * sB2 / (1 + 0.69 * sB_125)**(5 / 6)
    return lnX, lnY


C_AP817 = 8 * math.pi**2 * 0.033 / (2 * 1.23)    # = 1.0592: AP (8.17)'nin σ_R² birimindeki katsayısı


def sigma_G2_kesin(Theta, Lambda, sR2, Ql):
    """İç ölçekli zayıf dalgalanma boylamsal çalkantısı σ_G², KESİN: AP (8.17) integrali,
    değiştirilmiş atmosfer spektrumuyla (AP 3.22, κ_l = 3.3/l0, κ0 = 0 — AP 9.104 ile aynı tanım):
        σ_G² = 1.0592·σ_R² ∫₀¹ dξ ∫₀^∞ η^(−11/6)·g(η/Q_l)·e^(−Λξ²η)·[1 − cos(aη)] dη
        g(x) = [1 + 1.802·x^(1/2) − 0.254·x^(7/12)]·e^(−x),   a = ξ(1 − Θ̄ξ),  η = Lκ²/k
    g'nin her terimi için η-integrali kapalı biçimdedir (−2 < s < 0; analitik devam):
        ∫₀^∞ η^(s−1)·e^(−pη)·[1 − cos(aη)] dη = Γ(s)·[p^(−s) − Re((p + ia)^(−s))],  p = Λξ² + 1/Q_l
        s = −5/6 (Kolmogorov), −1/3 (1.802 terimi), −1/4 (−0.254 terimi)
    Kalan düzgün ξ-integrali uyarlamalı kuadratürle alınır (ξ = t⁶ dönüşümü uç davranışını düzeltir).
    Köşeli parantez a ≪ p iken (Q_l ≪ 1) iki yakın sayının farkıdır; iptalsiz biçimde hesaplanır (Rev. 3.2, test 19):
        p^(−s) − Re((p + ia)^(−s)) = p^(−s)·[2·sin²(sθ/2) − cos(sθ)·expm1(−(s/2)·ln(1 + u²))],  u = a/p, θ = atan u
    AP (9.104) yaklaşığının yerini alır: o, Λ ≳ 0.5 ve Q_l ≲ 10'da %13 ile 7 kat sapar ve Q_l → ∞'da
    kesin ₂F₁ yerine cebirsel yaklaşığa (AP 8.23) iner. Bu fonksiyon Q_l → ∞'da σ_B²'ye (₂F₁) iner (test 3)
    ve bağımsız çift integralle doğrulanır (test 9)."""
    Tb = 1 - Theta
    katsayilar = [(s, c * math.gamma(s)) for s, c in
                  ((-5 / 6, 1.0), (-1 / 3, 1.802 * Ql**-0.5), (-1 / 4, -0.254 * Ql**(-7 / 12)))]

    def integrand(t):
        xi = t**6
        p, a = Lambda * xi**2 + 1 / Ql, xi * (1 - Tb * xi)
        teta, ln1u2 = math.atan(a / p), math.log1p((a / p)**2)
        return 6 * t**5 * sum(c * p**-s * (2 * math.sin(s * teta / 2)**2 - math.cos(s * teta) * math.expm1(-s / 2 * ln1u2))
                              for s, c in katsayilar)

    return C_AP817 * sR2 * integrate.quad(integrand, 0, 1, limit=200, epsabs=0, epsrel=1e-10)[0]


def log_varyanslar_ic_dis_olcek(Theta, Lambda, sR2, L, g):
    """İç ve dış ölçekli log-ışınım varyansları. σ_G²: AP (8.17) + (3.22) kesin (sigma_G2_kesin);
    büyük/küçük ölçek: AP (9.106)–(9.112) (κ_l = 3.3/l0, κ0 = 8π/L0). Θ, Λ yerine GSM etkin
    parametreleri konur. Dönüş: (σ²_lnX, σ²_lnY, σ_G², Q_l)."""
    k = dalga_sayisi(g)
    Ql = 10.89 * L / (k * g.l0**2)                 # iç ölçek parametresi (AP 9.104)
    Q0 = 64 * math.pi**2 * L / (k * g.L0**2)       # dış ölçek parametresi (AP 9.110)
    Tb = 1 - Theta                                 # Θ̄
    sG2 = sigma_G2_kesin(Theta, Lambda, sR2, Ql)   # zayıf dalgalanma boylamsal bileşeni

    # (9.109): büyük ölçekli uzaysal frekans kesimi η_X
    c = 1 / 3 - Tb / 2 + Tb**2 / 5
    etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2)
                + 0.47 * sR2 * Ql**(1 / 6) * (c / (1 + 2.20 * Tb))**(6 / 7))

    # (9.106), (9.108), (9.110): σ²_lnX = F(η_X) − F(η_X·Q0/(η_X + Q0))   (l0 etkisi − L0 etkisi)
    #   F(η) = 0.49·σ_R²·c·u^(7/6)·(1 + 1.75·r^(1/2) − 0.25·r^(7/12)),  u = η·Q_l/(η + Q_l),  r = u/Q_l
    # F, u'nun kuvvetlerinin toplamıdır ve ikinci terimde 1/u₂ = 1/u₁ + 1/Q0 olduğundan fark iptalsiz yazılır
    # (Rev. 3.2; Q0 ≫ η_X iken doğrudan fark basamak kaybeder, test 19):
    #   σ²_lnX = 0.49·σ_R²·c·Σ_j a_j·u₁^(p_j)·[−expm1(−p_j·ln(1 + u₁/Q0))]
    #   (a_j, p_j) = (1, 7/6), (1.75·Q_l^(−1/2), 5/3), (−0.25·Q_l^(−7/12), 7/4)
    u1 = etaX * Ql / (etaX + Ql)
    ln_oran = math.log1p(u1 / Q0)
    lnX = 0.49 * sR2 * c * sum(a_ * u1**p_ * -math.expm1(-p_ * ln_oran)
                               for a_, p_ in ((1.0, 7 / 6), (1.75 * Ql**-0.5, 5 / 3), (-0.25 * Ql**(-7 / 12), 7 / 4)))
    lnY = 0.51 * sG2 / (1 + 0.69 * sG2**1.2)**(5 / 6)                # (9.112)
    return lnX, lnY, sG2, Ql


# =============================================================================
# 4. SICAK NOKTA İSTATİSTİĞİ
# =============================================================================
def gamma_gamma_parametreleri(lnX, lnY):
    """α = 1/(exp(σ²_lnX) − 1),  β = 1/(exp(σ²_lnY) − 1)   (AP 9.138). Dalgalanma yoksa ∞."""
    return tuple(math.inf if s2 <= 0 else 1 / math.expm1(s2) for s2 in (lnX, lnY))


SICAK_GRUP_ORANI = 1.10   # radyal gruplarda σ_X²'nin grup içindeki en büyük oranı (sicak_nokta_carpani; doğruluk notu orada)
SICAK_TEK_GRUP_ESIGI = 1e-4      # tek grubun (ln h_p < −4) kuyruk olasılığına olası katkısının p'ye oranı üst sınırı


def sicak_nokta_carpani(alfa, beta, beta_p, p, Cr=0.0):
    """h = h_p·X·Y için P(h > q) = p eşitliğini sağlayan q'yu döndürür (q: I_LT,0'a göre çarpan).
        X ~ Gamma(α, ölçek 1/α),  Y ~ Gamma(β, ölçek 1/β)  → ortalaması 1 gamma-gamma (AP 9.134–9.138)
        h_p = exp(−2r²/W_LT²), r ~ Rayleigh             → P(h_p ≤ u) = u^β_p  (FH)
    Yöntem: ln h = ln X + ln Y + ln h_p. Her terimin olasılık kütlesi log-uzayda eşit genişlikli
    hücrelere birikimli dağılım farkıyla dağıtılır (kütle korunur, h_p'nin z = 0'daki süreksizliği
    de doğru temsil edilir); kütleler FFT ile evriştirilir ve üst kuyruk olasılığının p olduğu nokta
    hücre kenarları arasında doğrusal ara değerle bulunur.
    Radyal bileşen (Cr > 0): hüzme merkezi nişan noktasından r kadar kaydığında eksen dışı çalkantı
    σ²_I,r = Cr·r²/W_LT², AP (12.80)'deki gibi büyük ölçekli varyansa eklenir: α(r) = 1/(1/α + σ²_I,r).
    ln h_p = −2r²/W_LT² olduğundan r²/W_LT² = −ln h_p/2; X ile h_p bu yüzden bağımlıdır. ln h_p ekseni,
    σ_X²'nin grup içinde en fazla SICAK_GRUP_ORANI (1.10, yani %10) katı değiştiği gruplara bölünür (ln h_p < −4,
    yani h_p < 0.02, tek grup); her grupta α, kütle ağırlıklı ortalama σ_X²'den alınır ve
    Σ_grup [ln X_α ⊛ (ln h_p | grup)] toplamı ln Y ile evriştirilir.
    Tek grup sınaması (Rev. 3.2): tek grubun bulunan niceliğe katkısının üst sınırı (_tek_grup_katki_ln) p'nin
    SICAK_TEK_GRUP_ESIGI (10⁻⁴) katını aşarsa tek grup kaldırılır ve bütün hücreler oran kuralıyla gruplanarak hesap
    yinelenir. Rev. 3.1'de bu sınama yoktu: titreşim hüzmeden çok büyük ve p büyükken (kabaca β_p ≲ p; ör.
    p = 10⁻²'de β_p ≲ 0.006) nicelik bu gruba düşüyor, q %98'e kadar düşük (temkinsiz yönde) çıkıyordu (test 21).
    Sınamayı geçen durumlarda sonuç Rev. 3.1 ile bit düzeyinde aynıdır.
    Doğruluk (gruplamasız yarı-analitik kuyruk integraline göre): radyal terim yokken q'da < 10⁻⁵. Radyal terimle,
    grup içindeki α kütle ağırlıklı ortalamadan alındığından kuyruğa en çok katkı veren, nişan noktasına yakın
    hücreler kendi değerinden küçük bir α ile temsil edilir ve q çoğunlukla yukarı (temkinli yönde) kayar:
    test 13'teki üç vakada q'da < %0.1 (p'de < %1); 240 rastgele parametre kümesinde (β_p 10⁻³–300, p 10⁻²–10⁻⁶)
    −%1.7 … +%2.1 (Rev. 3.1: −%88 … +%2.3). Büyük farklar titreşimin hüzmeye göre büyük olduğu (β_p ≲ birkaç)
    durumlarda çıkar. SICAK_GRUP_ORANI = 1.01 alınırsa fark %0.25'in altına iner (120 kümede −%0.004 … +%0.25),
    ama hesap yaklaşık yedi kat uzar. Hücre içi doğrusal ara değer ve grupların menzille değişmesi q'ya
    menzile göre 10⁻⁶–10⁻⁴ genlikli basamaklar da ekler; iki modelin q eğrileri neredeyse paralelken bu, kesişim
    menzilini metrelerce kaydırabilir.
    Standart sapması 5e-4'ün altındaki bileşenler sabit (1) kabul edilir (etkisi < %0.2).
    Nicelik log-uzay ızgarasının dışındaysa RuntimeError verir; hesapla() bunu o model için NaN ve uyarıya çevirir."""
    z_min, z_max = -30.0, 8.0

    # Her bileşenin log-uzaydaki standart sapması: ln X, ln Y için √ψ₁(·), ln h_p için 1/β_p
    ss = {"X": math.sqrt(polygamma(1, alfa)) if math.isfinite(alfa) else 0.0,
          "Y": math.sqrt(polygamma(1, beta)) if math.isfinite(beta) else 0.0,
          "H": 1 / beta_p if math.isfinite(beta_p) else 0.0}
    etkin = [ad for ad, s in ss.items() if s >= 5e-4]
    if not etkin:
        return 1.0

    dz = min(2e-3, min(ss[ad] for ad in etkin) / 10)
    kenar = z_min + dz * np.arange(round((z_max - z_min) / dz) + 1)   # hücre kenarları
    n = len(kenar) - 1

    def gamma_kutle(a):      # P(ln X ≤ z) = P(X ≤ e^z) = düzenlenmiş eksik gamma γ(a, a·e^z)/Γ(a)
        return np.diff(gammainc(a, a * np.exp(kenar)))

    mH = np.diff(np.exp(beta_p * np.minimum(kenar, 0.0))) if "H" in etkin else None   # z_min altı atılır
    N = 1 << math.ceil(math.log2(len(etkin) * n))     # doğrusal (dairesel olmayan) evrişim için
    m = len(etkin)
    alt_kenar = m * z_min + (np.arange(N) + (m - 1) / 2) * dz   # toplam hücrelerinin alt kenarları
    radyal = Cr > 0 and "X" in etkin and "H" in etkin  # radyal: α, h_p ile birlikte değişir
    if radyal:
        zH = kenar[:-1] + dz / 2                      # hücre ortası (ln h_p)
        s2X = 1 / alfa + Cr * np.maximum(-zH, 0.0) / 2
        grup_ince = np.floor(np.log(s2X * alfa) / math.log(SICAK_GRUP_ORANI)).astype(int)
        grup_tek = np.where(zH < -4.0, int(math.log((1 / alfa + 2 * Cr) * alfa) / math.log(SICAK_GRUP_ORANI)) + 1,
                            grup_ince)               # ln h_p < −4 (h_p < 0.02) tek grup

    def nicelik(grup):                                # ln q; grup: radyal gruplama dizisi (radyal değilse None)
        spektrum = np.ones(N // 2 + 1, dtype=complex)
        if "Y" in etkin:
            spektrum *= np.fft.rfft(gamma_kutle(beta), N)
        if grup is not None:
            XH = np.zeros(N // 2 + 1, dtype=complex)
            for gi in np.unique(grup[mH > 0]):
                w = np.where(grup == gi, mH, 0.0)
                if w.sum() < 1e-16:                   # ihmal edilebilir kütle; alt taşmalı 0/0'ı da önler
                    continue
                XH += np.fft.rfft(gamma_kutle(w.sum() / (w * s2X).sum()), N) * np.fft.rfft(w, N)
            spektrum *= XH
        else:
            if "X" in etkin:
                spektrum *= np.fft.rfft(gamma_kutle(alfa), N)
            if "H" in etkin:
                spektrum *= np.fft.rfft(mH, N)
        toplam = np.fft.irfft(spektrum, N)            # ln h'nin hücre kütleleri
        kuyruk = np.cumsum(toplam[::-1])[::-1]        # P(ln h ≥ alt_kenar_i)
        if not np.any(kuyruk <= p) or kuyruk[0] <= p:
            raise RuntimeError("Sıcak nokta niceliği hesap aralığının dışında")
        i = int(np.argmax(kuyruk <= p))
        return alt_kenar[i - 1] + dz * (kuyruk[i - 1] - p) / (kuyruk[i - 1] - kuyruk[i])

    if not radyal:
        return float(math.exp(nicelik(None)))
    z_p = nicelik(grup_tek)
    # Tek grup sınaması (Rev. 3.2): ln h_p < −4 hücrelerinin P(h > e^z_p)'ye katkısının üst sınırı p'nin
    # SICAK_TEK_GRUP_ESIGI katını aşarsa (titreşim hüzmeden çok büyük, nicelik bu hücrelere dayanıyor olabilir),
    # tek grup kaldırılır ve bütün hücreler oran kuralıyla gruplanarak yeniden hesaplanır (test 21).
    if _tek_grup_katki_ln(z_p, alfa, beta, beta_p, Cr, dz) > math.log(SICAK_TEK_GRUP_ESIGI * p):
        z_p = nicelik(grup_ince)
    return float(math.exp(z_p))


def _tek_grup_katki_ln(z_p, alfa, beta, beta_p, Cr, dz):
    """sicak_nokta_carpani'daki tek grubun (ln h_p < −4 hücreleri) P(h > q)'ya gerçek katkısının üst sınırının logaritması,
    q = e^z_p. Hücre başına genelleştirilmiş Markov eşitsizliği: P(X·Y > c) ≤ E[(X·Y)^k]/c^k, c = q·e^(−z), k = 1…16.
    Gamma(α, 1/α) için E[X^k] = Π_{i<k}(1 + i/α) α küçüldükçe büyür; 1 neperlik her aralıkta en ağır kuyruklu hücrenin α'sı
    (alt uç, α = 1/(1/α + Cr·|z|/2)) ve kütle için Σ kütle·e^(k·z) ≤ β_p/(β_p + k)·e^((β_p + k)·z_üst) alınır; her aralığa
    en sıkı k seçilir, aralıklar toplanır (2 güvenlik çarpanıyla). Sınır hücrelerin gerçek α'ları için geçerlidir: sınama
    geçerse tek grup q'yu ancak ihmal edilebilir ölçüde küçültebilir. Temsil α'sı −4'e yakın hücrelerinkinden küçük olduğundan
    q'yu biraz büyütebilir (temkinli yönde; 2 000 rastgele kümenin sınamayı geçen 1 807'sinde en çok %0.1)."""
    terimler = []
    for j in range(26):                               # [−5 − j, −4 − j], z_min = −30'a kadar
        z_ust, z_alt = -4.0 - j + (dz if j == 0 else 0.0), -5.0 - j
        a_alt = 1 / (1 / alfa - Cr * z_alt / 2)       # aralığın en ağır kuyruklu hücresi
        lnE, en_iyi = 0.0, math.inf
        for k in range(1, 17):
            if k > 1:
                lnE += math.log1p((k - 1) / a_alt) + (math.log1p((k - 1) / beta) if math.isfinite(beta) else 0.0)
            en_iyi = min(en_iyi, math.log(beta_p / (beta_p + k)) + (beta_p + k) * z_ust - k * z_p + lnE)
        terimler.append(en_iyi)
    t0 = max(terimler)
    return math.log(2.0) + t0 + math.log(sum(math.exp(t - t0) for t in terimler))


# =============================================================================
# 5. KOHERANS, UYARLAMALI OPTİK (AO) VE TAKİP
# =============================================================================
# Değiştirilmiş spektrumun (AP 3.22) terimleri: Φn ∝ Σ c_j·(κ/κ_l)^p_j·κ^(−11/3)·exp(−κ²/κ_l²);
# κ-integralinde her terim s_j = (p_j − 5/3)/2 üssünü verir (sigma_G2_kesin ile aynı s değerleri).
SPEKTRUM_TERIMLERI = ((-5 / 6, 1.0), (-1 / 3, 1.802), (-1 / 4, -0.254))    # (s_j, c_j)
# Kolmogorov sınırı: D = D_KOLM·Cn²k²L·ρ^(5/3) (düzlem; küresel dalgada 3/8'i). AP (6.63): 2.91
D_KOLM = 4 * math.pi**2 * 0.033 * -math.gamma(-5 / 6) / math.gamma(11 / 6) / 2**(5 / 3)   # = 2.914


def bir_eksi_hyp1f1(s, x):
    """1 − ₁F₁(s; 1; −x), x ≥ 0 (yapi_fonksiyonu'nun köşeli parantezi). Küçük x'te ₁F₁ ≈ 1 olduğundan doğrudan fark
    basamak kaybeder; Rev. 3.1'de küresel dalga ξ-integralindeki IntegrationWarning'in kaynağı buydu. x < 0.5'te fark
    seriyle doğrudan toplanır: 1 − ₁F₁ = −Σ_{n≥1} (s)_n·(−x)^n/(n!)², ardışık terim oranı |s + n − 1|·x/n² < x/n
    (en çok ~20 terim). x ≥ 0.5'te doğrudan fark en çok bir basamak kaybeder (test 18)."""
    if x >= 0.5:
        return 1.0 - hyp1f1(s, 1.0, -x)
    terim, toplam = 1.0, 0.0
    for n in range(1, 60):
        terim *= (s + n - 1) * -x / (n * n)
        toplam -= terim
        if abs(terim) <= 1e-17 * abs(toplam):
            break
    return toplam


def yapi_fonksiyonu(rho, L, g, dalga):
    """Dalga yapı fonksiyonu D(ρ) [rad²] (Markov yaklaşımı; zayıf ve güçlü dalgalanmada geçerli):
        düzlem  (AP 6.58): D(ρ) = 8π²k²L ∫₀^∞ κ·Φn(κ)·[1 − J0(κρ)] dκ
        küresel (AP 6.67): aynı, J0(κρ) yerine ∫₀¹ J0(κρξ) dξ
    Φn: değiştirilmiş spektrum (κ_l = 3.3/l0, Hill tümseği dahil), L0 = ∞. Her spektrum terimi için
    κ-integrali kapalı biçimdedir (AP Ek III, Tablo I–II ile aynı yaklaşım):
        D(ρ) = 4π²·0.033·Cn²·k²·L·κ_l^(−5/3)·Σ_j c_j·Γ(s_j)·[1 − ₁F₁(s_j; 1; −x)],   x = (κ_l·ρ/2)²
    Küresel dalgada köşeli parantez ξ üzerinden ortalanır (x → x·ξ²). Sınırlar (test 14):
        ρ ≫ l0 → D_KOLM·Cn²k²L·ρ^(5/3) (Kolmogorov);   ρ ≪ l0 → D ∝ ρ² (iç ölçek bölgesi)."""
    if g.Cn2 == 0:
        return 0.0
    kl = 3.3 / g.l0
    x = (kl * rho / 2)**2

    def koseli(x_):
        return sum(c * math.gamma(s) * bir_eksi_hyp1f1(s, x_) for s, c in SPEKTRUM_TERIMLERI)

    if dalga == "duzlem":
        ortalama = koseli(x)
    else:
        ortalama = integrate.quad(lambda xi: koseli(x * xi * xi), 0, 1, epsabs=0, epsrel=1e-10, limit=200)[0]
    return 4 * math.pi**2 * 0.033 * g.Cn2 * dalga_sayisi(g)**2 * L * kl**(-5 / 3) * ortalama


def yapi_yaricapi(L, g, dalga, D_hedef):
    """D(ρ) = D_hedef denkleminin kökü ρ [m]. D, ρ ile tekdüze artar; kök ln ρ üzerinde Brent yöntemiyle,
    Kolmogorov tahmininin 10⁻³–10³ katı aralığında bulunur. Cn² = 0 ise ∞."""
    if g.Cn2 == 0:
        return math.inf
    agirlik = 1.0 if dalga == "duzlem" else 3 / 8
    tahmin = (D_KOLM * agirlik * g.Cn2 * dalga_sayisi(g)**2 * L / D_hedef)**(-3 / 5)
    f = lambda u: math.log(yapi_fonksiyonu(math.exp(u), L, g, dalga) / D_hedef)
    return math.exp(optimize.brentq(f, math.log(tahmin * 1e-3), math.log(tahmin * 1e3), xtol=1e-10))


def koherans_parametreleri(L, g):
    """Düzlem (pl) ve küresel (sp) dalga için koherans ve AO parametreleri:
        ρ0 : uzaysal koherans yarıçapı, D(ρ0) = 2             (AP s. 193; Kolmogorov'da AP 6.64, 6.71)
        r0 : Fried parametresi, D(r0) = 6.88 rad²             (FR; Kolmogorov'da r0 = 2.10·ρ0)
        f_G = 0.427·V/r0   Greenwood frekansı                 (GW; kitabın "1/τ0" tanımı 7.5 kat büyüktür)
        τ0  = 0.314·r0/V   koherens süresi, f_G·τ0 = 0.134    (AP 14.38–14.39)
        θ0  = 0.314·r0,sp/L izoplanatik açı                   (AP 14.37, sabit Cn²)
    Yatay yolda AO/FSM için küresel dalga değerleri geçerlidir (Varsayım 12)."""
    V = g.V_dik
    p = {}
    for dalga, e in (("duzlem", "pl"), ("kuresel", "sp")):
        p["rho0_" + e] = yapi_yaricapi(L, g, dalga, 2.0)
        p["r0_" + e] = r0 = yapi_yaricapi(L, g, dalga, 6.88)
        p["fG_" + e] = 0.427 * V / r0
        p["tau0_" + e] = 0.314 * r0 / V
    p["theta0"] = 0.314 * p["r0_sp"] / L
    return p


def _gezinme_cekirdegi(W2, c):
    """W^(−1/3) − (W² + c)^(−1/6) iptalsiz biçimde: −W^(−1/3)·expm1(−ln(1 + c/W²)/6)  (W2 = W², c = κ0⁻²).
    W² ≫ κ0⁻² iken (hüzme dış ölçekten çok büyük) doğrudan fark iki yakın sayının farkıdır ve basamak kaybeder."""
    return -W2**(-1 / 6) * math.expm1(-math.log1p(c / W2) / 6)


def _gezinme_saglam(Wc2, Th0, La0, NS, T, c):
    """isin_gezinmesi integralinin sağlam yolu (yalnız QUADPACK kitabın ξ değişkeninde yakınsamadığında kullanılır).
    Değişken s = 1 − ξ (vericiye uzaklık): hüzme vericiden s ≈ 1/A'dan sonra büyür (A = |Θ0 − 1|, M²Λ0, T^(1/3.2),
    T = 1.63·σ_R^(12/5)·Λ0) ve bu yapı s'de tam bağıl hassasiyetle çözülür. Odak yol üzerindeyse (Θ0 < 0) doğrusal terim
    (1 − Θ0)·(s_f − s) biçiminde iptalsiz hesaplanır; tepe genişliği δ'dır. Kırılma noktaları: s = 1/A'dan ve
    s_f ± δ'dan başlayarak 4'er kat. Dönüş: (integral, hata kestirimi, yakınsadı mı)."""
    sf = 1 / (1 - Th0) if Th0 < 0 else None

    def fs(s):
        d = (1 - Th0) * (sf - s) if sf is not None else 1 + (Th0 - 1) * s
        W2 = Wc2 * (d * d + NS * La0 * La0 * s * s + T * s**3.2)
        return (1 - s) * (1 - s) * _gezinme_cekirdegi(W2, c)

    nokta = []
    A = max(abs(Th0 - 1), math.sqrt(NS) * La0, T**(1 / 3.2))
    if A > 2:
        s = 1 / A
        while s < 0.5:
            nokta.append(s)
            s *= 4
    if sf is not None:
        nokta.append(sf)
        dd = max(sf * 1e-15, math.sqrt(NS * La0 * La0 * sf * sf + T * sf**3.2) / (1 - Th0))
        while dd < 0.5 * min(sf, 1 - sf):
            nokta += [sf - dd, sf + dd]
            dd *= 4
    sonuc = integrate.quad(fs, 0, 1, points=nokta, limit=200 + 2 * len(nokta), epsabs=0, epsrel=1e-10, full_output=1)
    return sonuc[0], sonuc[1], len(sonuc) == 3


def isin_gezinmesi(L, g, kirinim=False):
    """Işın gezinmesi (anlık hüzme merkezinin kayması) varyansı ⟨r_c²⟩ [m²], tüm dalgalanma rejimleri
    (AP 7.63; geometrik optik yaklaşımı AP 6.92, üstel dış ölçek AP 6.90, κ0 = 2π/L0):
        ⟨r_c²⟩ = 7.25·Cn²·L³ ∫₀¹ ξ²·{ W(ξ)^(−1/3) − [W(ξ)² + κ0^(−2)]^(−1/6) } dξ,   ξ = 1 − z/L
        W(ξ)² = W_c²·[ (Θ0 + Θ̄0·ξ)² + 1.63·σ_R^(12/5)·Λ0·(1 − ξ)^(16/5) ]        (AP 7.62, 2. satır)
    W(ξ): büyük ölçek filtresinin yarıçapı (yalnız hüzmeden büyük girdaplar hüzmeyi saptırır).
    kirinim=True: filtreye serbest uzay kırınımı N_S·Λ0²·(1 − ξ)² de eklenir (AP 7.62 ilk satırı; GSM için
    N_S = M⁴). Kitap bu terimi atar (s. 203); uzak alanda (Λ0 ≫ 1) bu, gezinmeyi abartır. İki değer bir
    belirsizlik aralığıdır (üst: AP 7.63, alt: kırınımlı). Zayıf dalgalanmada ve kolime hüzmede AP (6.97)'ye,
    κ0 = 0'da AP (6.94)'e iner (test 15).
    Sayısal yöntem (Rev. 3.2): küme parantezi iptalsiz biçimde (_gezinme_cekirdegi) hesaplanır. İntegral önce kitabın
    ξ değişkeninde alınır; QUADPACK yakınsamazsa (hüzme yol boyunca bin kattan fazla büyüdüğünde ya da odak vericiye
    çok yakın olduğunda ekstrapolasyon tablosu bozulur, sonuç negatif bile çıkabilir) _gezinme_saglam ile yeniden
    alınır. İkisi de yakınsamazsa uyarı verilir (test 17)."""
    if g.Cn2 == 0:
        return 0.0
    Wc2, Th0, La0 = cikis_parametreleri(L, g)
    sR_125 = rytov_varyansi(L, g)**1.2
    NS = g.M2**2 if kirinim else 0.0
    k0 = 2 * math.pi / g.L0

    def f(xi):
        W2 = Wc2 * ((Th0 + (1 - Th0) * xi)**2 + NS * La0**2 * (1 - xi)**2 + 1.63 * sR_125 * La0 * (1 - xi)**3.2)
        return xi**2 * _gezinme_cekirdegi(W2, k0**-2)

    odak = [-Th0 / (1 - Th0)] if Th0 < 0 else None     # geometrik odak yol üzerindeyse (Θ0 + Θ̄0·ξ = 0)
    sonuc = integrate.quad(f, 0, 1, points=odak, limit=200, epsabs=0, epsrel=1e-10, full_output=1)
    deger, hata, yakinsadi = sonuc[0], sonuc[1], len(sonuc) == 3
    if not yakinsadi or not deger > 0:
        d2, h2, y2 = _gezinme_saglam(Wc2, Th0, La0, NS, 1.63 * sR_125 * La0, k0**-2)
        if d2 > 0 and (y2 or not deger > 0 or h2 < hata):
            deger, yakinsadi = d2, y2
    if not (yakinsadi and deger > 0):
        warnings.warn(f"L = {L:g} m: ışın gezinmesi integrali{' (kırınımlı)' if kirinim else ''} tam yakınsamadı; "
                      + ("⟨r_c²⟩ yaklaşık değerdir" if deger > 0 else "⟨r_c²⟩ NaN"))
    return 7.25 * g.Cn2 * L**3 * deger if deger > 0 else math.nan


# =============================================================================
# 6. TEK MENZİL İÇİN TÜM ÇIKTILAR (tablolar ve grafikler yalnızca bunu çağırır)
# =============================================================================
def hesapla(L, g):
    """Menzil L [m] için tüm çıktılar (SI birimlerinde) sözlük olarak döner."""
    girdileri_dogrula(g)
    if L <= 0:
        raise ValueError("L > 0 olmalı")

    k = dalga_sayisi(g)

    # Güç (Beer–Lambert): açık durumdaki güç ve zaman ortalaması için doluluk oranı
    T = g.T_1km**(L / 1000)
    P_acik = g.P0 * T

    # Spot yarıçapları (kareleri toplanır: bağımsız süreçlerin evrişimi)
    Wfs2 = serbest_uzay_yaricapi2(L, g)
    WLT2 = Wfs2 + turbulans_genislemesi2(L, g)
    Wtop2 = WLT2 + 2 * (g.sigma_jit * L)**2          # radyal RMS σ_r → eksen başına σ_r²/2

    # Ortalama güç yoğunlukları (açık durum, nişan noktası) [W/m²]
    I_LT0 = 2 * P_acik / (math.pi * WLT2)            # titreşimsiz uzun süreli tepe
    I_ort = 2 * P_acik / (math.pi * Wtop2)           # titreşim dahil ortalama

    # Çalkantı: iki model. Geçerlilik her menzilde alıcı düzleminde (Θ_ed, Λ_ed/M²) sınanır
    # (Varsayım 7; calkanti_alani). Kutu içinde (9.97) ve (9.109) tabanları pozitiftir (test 11).
    sR2 = rytov_varyansi(L, g)
    Th, La, _ = gsm_etkin_parametreler(L, g)
    alan = calkanti_alani(Th, La, g.M2)
    if alan == "disinda":
        warnings.warn(f"L = {L:g} m: Θ_ed = {Th:.3g}, Λ_ed/M² = {La / g.M2:.3g} geçerlilik kutusu "
                      "dışında; çalkantı ve sıcak nokta NaN (Varsayım 7)")
        sB2 = lnX_K = lnY_K = lnX_i = lnY_i = q_K = q_i = math.nan
    else:
        if alan == "ekstrapolasyon":
            warnings.warn(f"L = {L:g} m: Θ_ed = {Th:.3g}, Λ_ed/M² = {La / g.M2:.3g} kolime/ıraksak "
                          "bölgesinin dışında; çalkantı ekstrapolasyonla hesaplandı (Varsayım 7)")
        sB2 = huzme_rytov_varyansi(Th, La, sR2)
        if sB2 < 0:
            raise ValueError(f"σ_B² < 0 (L = {L:g} m): model geçerlilik dışında")
        lnX_K, lnY_K = log_varyanslar_kolmogorov(sB2, Th)
        lnX_i, lnY_i, _, Ql = log_varyanslar_ic_dis_olcek(Th, La, sR2, L, g)
        if Ql < 1:
            warnings.warn(f"L = {L:g} m: Q_l = {Ql:.2g} < 1, iç ölçek modeli sınırında")

        # Anlık sıcak nokta (p olasılıkla aşılan). Radyal çalkantı katsayısı σ²_I,r = Cr·r²/W_LT²:
        # Kolmogorov AP (9.88) [GSM: 16.69], l0,L0 modeli AP (9.113) dış ölçek çarpanıyla (Varsayım 9)
        Le = 2 * L / (k * WLT2)
        Cr_K = 4.42 * sR2 * Le**(5 / 6)
        Cr_i = Cr_K * max(0.0, 1 - 1.15 * (Le * L / (k * g.L0**2))**(1 / 6))
        beta_p = math.inf if g.sigma_jit == 0 else WLT2 / (2 * (g.sigma_jit * L)**2)
        # Nicelik FFT ızgarasının dışına düşerse o modelin sıcak noktası NaN olur ve uyarı verilir (Rev. 3.2;
        # Rev. 3.1'de RuntimeError bütün raporu durduruyordu). Tipik koşul β_p ≲ p/30: titreşim hüzmeden çok büyüktür,
        # hüzme nişan noktasına nadiren düşer ve q pratikte sıfırdır (< e⁻³⁰; test 20).
        q = {}
        for ad, lnX, lnY, Cr in (("Kolmogorov", lnX_K, lnY_K, Cr_K), ("l0,L0", lnX_i, lnY_i, Cr_i)):
            try:
                q[ad] = sicak_nokta_carpani(*gamma_gamma_parametreleri(lnX, lnY), beta_p, g.p_asim, Cr)
            except RuntimeError:
                warnings.warn(f"L = {L:g} m: sıcak nokta niceliği ({ad}) hesap aralığının dışında "
                              f"(β_p = {beta_p:.3g}, p = {g.p_asim:g}); I_sıcak NaN")
                q[ad] = math.nan
        q_K, q_i = q["Kolmogorov"], q["l0,L0"]

    # Koherans, AO ve takip (Varsayım 12–13). (7.45) ile (7.63) ayrı yaklaşımlar olduğundan çok zayıf
    # türbülansta ⟨r_c²⟩ > W_turb² çıkabilir; kısa süreli yarıçap serbest uzay değerinin altına indirilmez.
    koh = koherans_parametreleri(L, g)
    rc2_ust, rc2_alt = isin_gezinmesi(L, g), isin_gezinmesi(L, g, kirinim=True)
    WST2_ust, WST2_alt = max(WLT2 - rc2_ust, Wfs2), max(WLT2 - rc2_alt, Wfs2)
    tau_c = min(koh["rho0_sp"], math.sqrt(L / k)) / g.V_dik   # küçük ölçekli ışınım korelasyon süresi

    # PWM: açık-süre ve darbe başına ortalama enerji yoğunluğu
    t_on = math.inf if g.pwm_f == 0 else g.pwm_D / g.pwm_f

    return dict(
        L=L, T=T, P=P_acik,
        W_fs=math.sqrt(Wfs2), W_LT=math.sqrt(WLT2), W_top=math.sqrt(Wtop2),
        sR2=sR2, Theta=Th, Lambda=La, sB2=sB2,
        zayif=(sR2 < 1 and sR2 * La**(5 / 6) < 1),     # AP s. 264–265 ölçütü (yalnız etiket)
        sI2_K=math.expm1(lnX_K + lnY_K), sI2_i=math.expm1(lnX_i + lnY_i),
        I_LT0=I_LT0, I_ort=I_ort, I_zaman=g.pwm_D * I_ort,
        I_sicak_K=I_LT0 * q_K, I_sicak_i=I_LT0 * q_i,
        tau_c=tau_c, t_on=t_on,
        H_darbe=I_ort * t_on if math.isfinite(t_on) else math.nan,                 # darbe başına ortalama
        H_sicak_K=I_LT0 * q_K * t_on if math.isfinite(t_on) else math.nan,         # p olasılıkla aşılan
        H_sicak_i=I_LT0 * q_i * t_on if math.isfinite(t_on) else math.nan,         # (Varsayım 10)
        **koh,                                              # rho0_*, r0_*, fG_*, tau0_* (pl, sp), theta0
        rc_ust=math.sqrt(rc2_ust), rc_alt=math.sqrt(rc2_alt),
        W_ST=math.sqrt(WST2_ust), I_ST=2 * P_acik / (math.pi * WST2_ust),
        kazanc_ust=WLT2 / WST2_ust, kazanc_alt=WLT2 / WST2_alt,
    )


# =============================================================================
# 7. RAPORLAMA
# =============================================================================
def s3(x, en):
    """3 anlamlı basamak, sağa hizalı; sondaki ondalık noktası atılır (127. → 127, 0.750 kalır)."""
    return f"{x:#.3g}".rstrip(".").rjust(en)


def rapor_basligi(g):
    k = dalga_sayisi(g)
    print("=" * 118)
    print("  ATMOSFERİK LAZER YAYILIMI — HEDEF DÜZLEMİNDE GÜÇ YOĞUNLUĞU (Rev. 3.2)")
    print("=" * 118)
    print(f"  λ = {g.dalga_boyu*1e9:.1f} nm | P0 = {g.P0:g} W (CW, çıkışta) | M² = {g.M2:g} | "
          f"W0 = {g.W0*1e3:g} mm | z0 = {g.z0:g} m"
          + ("   (W0, z0: varsayılan yer tutucu değerler)" if (g.W0, g.z0) == (5e-3, 0.0) else ""))
    print(f"  Cn² = {g.Cn2:.1e} m^-2/3 | l0 = {g.l0*1e3:g} mm | L0 = {g.L0:g} m | V⊥ = {g.V_dik:g} m/s | "
          f"T_1km = {g.T_1km:g} | σ_jit = {g.sigma_jit*1e6:g} μrad (radyal RMS) | p = {g.p_asim:g}")
    print("  Sürüş: " + ("CW" if g.pwm_f == 0 else
                         f"PWM, D = {g.pwm_D:.0%}, f = {g.pwm_f:g} Hz, t_on = {g.pwm_D/g.pwm_f*1e3:.3g} ms")
          + f" | Menziller: {', '.join(f'{L:g}' for L in g.mesafeler)} m")
    print("-" * 118)
    print(f"  k = {k:.5e} rad/m | z_R = {rayleigh_menzili(g):.2f} m | "
          f"θ (yarı açı) = {g.M2*g.dalga_boyu/(math.pi*g.W0)*1e6:.1f} μrad | "
          f"BPP = {g.M2*g.dalga_boyu/math.pi*1e6:.3f} mm·mrad")
    print("-" * 118)
    print("  VARSAYIMLAR VE GEÇERLİLİK SINIRLARI")
    print(VARSAYIMLAR)


def tablo_huzme_ve_turbulans(sonuclar):
    print("  TABLO 1 — Hüzme boyutu ve türbülans (CW ve PWM için aynı)")
    print("  L [m] | T_atm | P [W] |  σ_R²  | Rejim       | σ_I² Kolm | σ_I² l0,L0 | W_fs [cm] | W_LT [cm] | W_top [cm] | τ_c [ms]")
    print("  " + "-" * 114)
    for r in sonuclar:
        rejim = "zayıf" if r["zayif"] else "orta-güçlü"
        print(f"  {r['L']:5.0f} | {r['T']:.3f} | {r['P']:5.2f} | {s3(r['sR2'], 6)} | {rejim:<11} | "
              f"{s3(r['sI2_K'], 9)} | {s3(r['sI2_i'], 10)} | {s3(r['W_fs']*100, 9)} | {s3(r['W_LT']*100, 9)} | "
              f"{s3(r['W_top']*100, 10)} | {r['tau_c']*1e3:8.2f}")
    print()


def tablo_guc_yogunlugu(sonuclar, baslik, g):
    pwm = g.pwm_f > 0                      # zaman ortalaması ve darbe enerjisi yalnız PWM'de ayrı bilgi taşır
    print(f"  TABLO 2 — Güç yoğunlukları [W/cm²], {baslik}")
    ust = ("  L [m] | I_LT,0 (titreşimsiz) | ⟨I⟩ açık | " + ("⟨I⟩ zaman | " if pwm else "")
           + "I_sıcak Kolm | I_sıcak l0,L0 | I_sıcak(l0)/⟨I⟩"
           + (" | H_darbe [J/cm²] | H_sıcak(l0) [J/cm²]" if pwm else ""))
    print(ust)
    print("  " + "-" * (len(ust) - 2))
    for r in sonuclar:
        satir = f"  {r['L']:5.0f} | {s3(r['I_LT0']*1e-4, 20)} | {s3(r['I_ort']*1e-4, 8)} | "
        if pwm:
            satir += f"{s3(r['I_zaman']*1e-4, 9)} | "
        satir += f"{s3(r['I_sicak_K']*1e-4, 12)} | {s3(r['I_sicak_i']*1e-4, 13)} | {s3(r['I_sicak_i']/r['I_ort'], 15)}"
        if pwm:
            isaret = "*" if r["t_on"] > r["tau_c"] else " "      # t_on > τ_c: H_sıcak üst sınır
            satir += f" | {s3(r['H_darbe']*1e-4, 15)} | {s3(r['H_sicak_i']*1e-4, 18)}{isaret}"
        print(satir)
    if pwm:
        print(f"  Açık-süre t_on = D/f = {s3(g.pwm_D / g.pwm_f * 1e3, 0)} ms. H_darbe = ⟨I⟩ açık · t_on (darbe başına "
              f"ortalama). t_on ≤ τ_c ise her darbe donmuş bir türbülans örneği görür.")
        print(f"  H_sıcak = I_sıcak(l0) · t_on: darbelerin p = {g.p_asim:g} kadarının aştığı enerji yoğunluğu (bandın üst "
              f"kenarı). t_on ≤ τ_c'de kesin; * işaretli satırlarda t_on > τ_c olduğundan üst sınırdır (τ_c: Tablo 1).")
    else:
        print("  CW: zaman ortalaması ⟨I⟩ açık'a eşittir; darbe başına enerji yoğunluğu yalnız PWM'de tanımlıdır.")
    print(f"  Sıcak nokta: açık durumda anlık şiddetin p = {g.p_asim:g} olasılıkla aşıldığı değer.\n")


def tablo_koherans_ao(sonuclar):
    print("  TABLO 3 — Koherans ve uyarlamalı optik (AO) parametreleri, iç ölçek dahil (Varsayım 12)")
    print("  L [m] | r0,pl [mm] | r0,sp [mm] | f_G,pl [Hz] | f_G,sp [Hz] | τ0,pl [ms] | τ0,sp [ms] | θ0 [μrad]")
    print("  " + "-" * 96)
    for r in sonuclar:
        print(f"  {r['L']:5.0f} | {s3(r['r0_pl']*1e3, 10)} | {s3(r['r0_sp']*1e3, 10)} | {r['fG_pl']:#11.4g} | "
              f"{r['fG_sp']:#11.4g} | {s3(r['tau0_pl']*1e3, 10)} | {s3(r['tau0_sp']*1e3, 10)} | {s3(r['theta0']*1e6, 9)}")
    print("  Yatay yolda hedefteki beacon'dan dönen dalga küreseldir: AO/FSM için 'sp' sütunları geçerlidir,")
    print("  'pl' (düzlem dalga) referanstır. r0: D(r0) = 6.88 rad²; f_G = 0.427·V/r0; τ0 = 0.314·r0/V; θ0 = 0.314·r0,sp/L.")
    print("  Servo gecikme hatası σ² = (f_G/f_3dB)^(5/3) rad²: σ² ≤ 0.1 rad² için f_3dB ≳ 4·f_G (Greenwood 1977).\n")


def tablo_gezinme_takip(sonuclar):
    print("  TABLO 4 — Işın gezinmesi ve ideal takip (FSM) — üst: AP 7.63, alt: kırınımlı tam filtre (Varsayım 13)")
    print("  L [m] | √⟨r_c²⟩ [cm] üst / alt | W_LT [cm] | W_ST [cm] | I_LT,0 [W/cm²] | I_ST takipli [W/cm²] | "
          "takip kazancı [%] üst / alt")
    print("  " + "-" * 114)
    for r in sonuclar:
        print(f"  {r['L']:5.0f} | {s3(r['rc_ust']*100, 12)} / {s3(r['rc_alt']*100, 8)} | {s3(r['W_LT']*100, 9)} | "
              f"{s3(r['W_ST']*100, 9)} | {s3(r['I_LT0']*1e-4, 14)} | {s3(r['I_ST']*1e-4, 20)} | "
              f"{100*(r['kazanc_ust']-1):#14.2f} / {100*(r['kazanc_alt']-1):#.2f}")
    print("  I_ST: türbülans gezinmesi ve platform titreşimi tamamen giderildiğinde tepe güç yoğunluğu (üst değerle).\n")


# =============================================================================
# 8. GRAFİKLER
# =============================================================================
def grafikleri_ciz(g, D_ornek=None, klasor="cikti", nokta=150):
    """Menzile bağlı çap, güç yoğunluğu ve çalkantı grafiklerini PNG olarak kaydeder."""
    import matplotlib.pyplot as plt

    os.makedirs(klasor, exist_ok=True)
    D = g.pwm_D if D_ornek is None else D_ornek      # zaman ortalaması için doluluk oranı (girdiden)
    L_min, L_max = min(g.mesafeler), max(g.mesafeler)  # grafik aralığı girdideki menzillerden
    if L_min == L_max:
        L_min, L_max = 0.5 * L_min, 1.5 * L_max
    Ls = np.linspace(L_min, L_max, nokta)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sonuc = [hesapla(L, g) for L in Ls]
    dizi = lambda anahtar: np.array([r[anahtar] for r in sonuc])

    # Şekil 1: hüzme çapları
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    ax.plot(Ls, 200 * dizi("W_fs"), "k--", label="Serbest uzay, 2W_fs (M² ile)")
    ax.plot(Ls, 200 * dizi("W_LT"), "b-", label="Türbülans dahil uzun süreli, 2W_LT")
    ax.plot(Ls, 200 * dizi("W_top"), "r-", label="Türbülans + titreşim, 2W_top")
    ax.set(xlabel="Menzil L [m]", ylabel="1/e² hüzme çapı [cm]",
           title="Hedef düzleminde hüzme çapı")
    ax.grid(True, ls=":")
    ax.legend()
    fig.tight_layout()
    yol1 = os.path.join(klasor, "huzme_capi.png")
    fig.savefig(yol1)
    plt.close(fig)

    # Şekil 2: güç yoğunlukları (log) ve çalkantı indeksleri
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)
    a1.fill_between(Ls, 1e-4 * dizi("I_sicak_K"), 1e-4 * dizi("I_sicak_i"), color="m", alpha=0.25,
                    label=f"Anlık sıcak nokta, p = {g.p_asim:g} (Kolmogorov – l0,L0)")
    # İki model menzil boyunca kesişebilir; bant hangisinin üstte olduğunu göstermediği için
    # her modelin sıcak noktası bandın üstüne ayrıca çizilir
    a1.semilogy(Ls, 1e-4 * dizi("I_sicak_K"), "m--", label="Sıcak nokta, Kolmogorov")
    a1.semilogy(Ls, 1e-4 * dizi("I_sicak_i"), "m-", label="Sıcak nokta, l0 ve L0 dahil")
    a1.semilogy(Ls, 1e-4 * dizi("I_LT0"), "b--", label="Titreşimsiz uzun süreli tepe, I_LT,0")
    a1.semilogy(Ls, 1e-4 * dizi("I_ort"), "r-", label="Ortalama, açık durum ⟨I⟩")
    if D < 1:                                          # PWM girdisinde zaman ortalaması
        a1.semilogy(Ls, 1e-4 * D * dizi("I_ort"), "g:", label=f"Zaman ortalaması, PWM D = {D:.0%}")
    a1.set(xlabel="Menzil L [m]", ylabel="Güç yoğunluğu [W/cm²]", title="Nişan noktasında güç yoğunluğu")
    a1.grid(True, which="both", ls=":")
    a1.legend(fontsize=9)

    a2.semilogy(Ls, dizi("sR2"), "k--", label="Rytov varyansı σ_R²")
    a2.semilogy(Ls, dizi("sI2_K"), "b-", label="σ_I², Kolmogorov (AP 16.65)")
    a2.semilogy(Ls, dizi("sI2_i"), "r-", label="σ_I², l0 ve L0 dahil (AP 8.17 + 9.106–9.112)")
    a2.set(xlabel="Menzil L [m]", ylabel="Boyutsuz", title="Eksen üzeri çalkantı indeksi")
    a2.grid(True, which="both", ls=":")
    a2.legend(fontsize=9)
    fig.tight_layout()
    yol2 = os.path.join(klasor, "guc_yogunlugu_ve_calkanti.png")
    fig.savefig(yol2)
    plt.close(fig)
    return yol1, yol2


# =============================================================================
# 9. DOĞRULAMA TESTLERİ
# =============================================================================
def dogrulama_testleri():
    """Model ve kodun bağımsız kontrolleri. Her test hesaplanan ve beklenen değeri yazdırır."""
    ref = Girdiler(dalga_boyu=455e-9, P0=20.0, M2=2.0, W0=5e-3, z0=0.0, Cn2=1e-14, l0=5e-3,
                   L0=10.0, V_dik=5.0, T_1km=0.85, sigma_jit=50e-6, p_asim=1e-3)
    gecti = []
    print("Not: testler sabit referans girdilerle çalışır; kullanıcı girdilerinden bağımsızdır.\n")

    def kontrol(ad, hesap, beklenen, tol):
        ok = abs(hesap - beklenen) <= tol * abs(beklenen)
        gecti.append(ok)
        print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {ad}: {hesap:.6g}  (beklenen {beklenen:.6g}, tolerans %{tol*100:g})")

    def dogru_mu(ad, kosul):
        gecti.append(bool(kosul))
        print(f"  [{'GEÇTİ' if kosul else 'KALDI'}] {ad}")

    print("1) Bağımsız el hesabı, L = 1 km (değerler hesap makinesiyle adım adım bulunmuştur)")
    r = hesapla(1000.0, ref)
    for ad, anahtar, el, carpan in [("σ_R²", "sR2", 0.831958, 1), ("W_fs [cm]", "W_fs", 5.81478, 100),
                                    ("W_LT [cm]", "W_LT", 5.97534, 100), ("W_top [cm]", "W_top", 9.25768, 100),
                                    ("⟨I⟩ açık [W/cm²]", "I_ort", 0.126277, 1e-4),
                                    ("I_LT,0 [W/cm²]", "I_LT0", 0.303112, 1e-4),
                                    ("Θ_ed", "Theta", 7.39391e-3, 1), ("Λ_ed", "Lambda", 0.171339, 1),
                                    ("σ_B² (₂F₁, mpmath ile)", "sB2", 0.207085, 1),
                                    ("σ_I² Kolmogorov", "sI2_K", 0.208605, 1)]:
        kontrol(ad, r[anahtar] * carpan, el, 1e-4)

    print("2) Dalga modeli sınırları (AP 8.20): düzlem dalga σ_B²/σ_R² → 1, küresel → 0.404")
    kontrol("düzlem dalga (Θ=1, Λ=0)", huzme_rytov_varyansi(1.0, 0.0, 1.0), 3.86 * math.cos(5 * math.pi / 12), 1e-9)
    kontrol("küresel dalga (Θ=0, Λ=0)", huzme_rytov_varyansi(0.0, 0.0, 1.0), 0.40393, 1e-4)
    alg = 3.86 * (0.40 * ((1 + 2 * r["Theta"])**2 + 4 * r["Lambda"]**2)**(5 / 12)
                  * math.cos(5 / 6 * math.atan((1 + 2 * r["Theta"]) / (2 * r["Lambda"])))
                  - 11 / 16 * r["Lambda"]**(5 / 6)) * r["sR2"]
    print(f"     bilgi: 1 km'de cebirsel yaklaşık (AP 8.23, üs +5/12) = {alg:.4f}, kesin = {r['sB2']:.4f}")

    print("3) Kesin σ_G² (AP 8.17 + 3.22): Q_l → ∞ iken Kolmogorov ₂F₁ biçimine (σ_B²) iner")
    for Th, La in ((1.0, 0.0), (0.0, 0.0), (0.3, 0.2), (7.39e-3, 0.171)):
        kontrol(f"Θ = {Th:g}, Λ = {La:g}, Q_l = 1e12", sigma_G2_kesin(Th, La, 1.0, 1e12),
                huzme_rytov_varyansi(Th, La, 1.0), 1e-3)
    print("     bilgi: kalan fark %0.03, 3.86 katsayısının yuvarlamasıdır")

    print("4) GSM serbest uzay özdeşliği: W_c²(Θ0² + N_SΛ0²) = ISO W_fs²")
    for z0 in (-50.0, 0.0, 50.0):
        g_z = replace(ref, z0=z0)
        kontrol(f"z0 = {z0:+.0f} m, L = 1 km", gsm_etkin_parametreler(1000.0, g_z)[2],
                serbest_uzay_yaricapi2(1000.0, g_z), 1e-10)

    print("5) Titreşim evrişimi (Monte Carlo): ortalama tepe = 2P/[π(W² + 2σ_r²L²)]")
    rng = np.random.default_rng(1)
    W, srL = 0.10, 0.08
    x, y = rng.normal(0, srL / math.sqrt(2), (2, 1_000_000))
    mc = np.mean(np.exp(-2 * (x**2 + y**2) / W**2)) * 2 / (math.pi * W**2)
    kontrol("MC / analitik", mc, 2 / (math.pi * (W**2 + 2 * srL**2)), 1e-2)

    print("6) Sıcak nokta niceliği: yalnız titreşim → analitik q = (1 − p)^(1/β_p)")
    kontrol("β_p = 0.8, p = 1e-3", sicak_nokta_carpani(math.inf, math.inf, 0.8, 1e-3), (1 - 1e-3)**(1 / 0.8), 1e-5)

    print("7) Sıcak nokta niceliği: FFT evrişimi ↔ Monte Carlo (α=1.0, β=1.1, β_p=1.0, p=1e-3)")
    a, b, bp = 1.0, 1.1, 1.0
    h = rng.gamma(a, 1 / a, 4_000_000) * rng.gamma(b, 1 / b, 4_000_000) * rng.random(4_000_000)**(1 / bp)
    kontrol("FFT / MC", sicak_nokta_carpani(a, b, bp, 1e-3), float(np.quantile(h, 1 - 1e-3)), 2e-2)

    print("8) Boyut analizi: tüm uzunluklar s = 1000 ile ölçeklenince (Cn² × s^(−2/3))")
    s = 1000.0
    g_s = replace(ref, dalga_boyu=ref.dalga_boyu * s, W0=ref.W0 * s, l0=ref.l0 * s, L0=ref.L0 * s,
                  Cn2=ref.Cn2 * s**(-2 / 3))
    L, Ls = 2000.0, 2000.0 * s

    def boyutsuzlar(L_, g_):
        sR2 = rytov_varyansi(L_, g_)
        Th, La, _ = gsm_etkin_parametreler(L_, g_)
        lnX_i, lnY_i, _, _ = log_varyanslar_ic_dis_olcek(Th, La, sR2, L_, g_)
        return sR2, huzme_rytov_varyansi(Th, La, sR2), lnX_i, lnY_i

    for ad, v1, v2 in zip(("σ_R² değişmez", "σ_B² değişmez", "σ²_lnX(l0,L0) değişmez", "σ²_lnY(l0) değişmez"),
                          boyutsuzlar(L, ref), boyutsuzlar(Ls, g_s)):
        kontrol(ad, v2, v1, 1e-9)
    kontrol("W_turb² ∝ s²", turbulans_genislemesi2(Ls, g_s) / s**2, turbulans_genislemesi2(L, ref), 1e-9)
    kontrol("W_fs² ∝ s²", serbest_uzay_yaricapi2(Ls, g_s) / s**2, serbest_uzay_yaricapi2(L, ref), 1e-9)

    # ---- 9–12: İLK-İLKE TESTLERİ — kapalı biçimler, kitabın temel integrallerine karşı ----
    print("9) Kapalı biçimler ↔ AP (8.17) çift integrali (doğrudan sayısal; kapalı biçim kullanmaz)")

    def ap817_cift_integral(Th, La, Ql=math.inf):
        """η: ilk yarım periyot + salınımlı QAWF kuadratürü, ξ: uyarlamalı kuadratür."""
        Tb = 1 - Th

        def ic(a, b):
            a = abs(a)
            if a == 0:
                return 0.0

            def G_(e):
                v = e**(-11 / 6) * math.exp(-b * e)
                if math.isfinite(Ql):
                    x = e / Ql
                    v *= (1 + 1.802 * x**0.5 - 0.254 * x**(7 / 12)) * math.exp(-x)
                return v

            e1 = math.pi / a
            return (integrate.quad(lambda e: G_(e) * (1 - math.cos(a * e)), 0, e1,
                                   limit=400, epsabs=0, epsrel=1e-10)[0]
                    + integrate.quad(G_, e1, np.inf, limit=400, epsabs=0, epsrel=1e-10)[0]
                    - integrate.quad(G_, e1, np.inf, weight="cos", wvar=a, limlst=200)[0])

        return C_AP817 * integrate.quad(lambda xi: ic(xi * (1 - Tb * xi), La * xi**2), 0, 1,
                                        limit=200, epsabs=0, epsrel=1e-8)[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.IntegrationWarning)
        for Th, La in ((1.0, 0.0), (7.39e-3, 0.171), (2.07e-4, 0.0288)):
            kontrol(f"σ_B² ₂F₁ (Θ = {Th:g}, Λ = {La:g})", huzme_rytov_varyansi(Th, La, 1.0),
                    ap817_cift_integral(Th, La), 5e-4)
        for Th, La, Ql in ((0.427, 0.989, 3.15), (0.5, 0.5, 1.0), (7.39e-3, 0.171, 31.5), (2.07e-4, 0.0288, 189.0)):
            kontrol(f"σ_G² kesin (Θ = {Th:g}, Λ = {La:g}, Q_l = {Ql:g})", sigma_G2_kesin(Th, La, 1.0, Ql),
                    ap817_cift_integral(Th, La, Ql), 1e-4)

    print("10) Uzun süreli eksen üzeri ortalama: Gauss yaklaşımı (AP 7.45) ↔ EHF tam integrali (AP 7.38–7.44)")
    Csp = 3 / 8 * 8 * math.pi**2 * 0.033 * math.gamma(1 / 6) / (2**(5 / 3) * 5 / 3 * math.gamma(11 / 6))  # 1.0927
    k = dalga_sayisi(ref)
    for L in (1000.0, 6000.0):
        r = hesapla(L, ref)
        Wfs2 = r["W_fs"]**2
        y = 0.5 * Csp * ref.Cn2 * k**2 * L * (4 * L * (2 * L / (k * Wfs2)) / k)**(5 / 6)   # AP 7.44, Λ → Λ_fs
        for ad, cj, W2 in (("titreşimsiz", 0.0, r["W_LT"]**2),
                           ("titreşim dahil", 2 * (ref.sigma_jit * L)**2 / Wfs2, r["W_top"]**2)):
            ehf = 2 * integrate.quad(lambda t: t * math.exp(-t * t * (1 + cj) - y * t**(5 / 3)),
                                     0, np.inf, epsabs=0, epsrel=1e-10)[0]
            kontrol(f"L = {L:g} m, {ad}: tepe oranı Gauss / EHF", Wfs2 / W2, ehf, 0.04)
    print("     bilgi: tolerans %4, (7.45) Gauss yaklaşımının bu senaryodaki bilinen hatası (≤ %3.2) içindir")

    print("11) Geçerlilik alanı (Varsayım 7): alıcı düzlemi çemberi, kutu sınırları, sınıflama ve NaN")
    zR = rayleigh_menzili(ref)
    artik = 0.0
    for s_ in (-2.0, 0.0, 0.5, 1.0, 2.0, 30.0):
        g_s = replace(ref, z0=s_ * zR)
        for L in np.geomspace(1.0, 5e4, 60):
            X, La, _ = gsm_etkin_parametreler(L, g_s)
            Y = La / ref.M2
            artik = max(artik, abs(X * X + Y * Y - X - s_ * Y))
    dogru_mu(f"çember X² + Y² − X − s·Y = 0, s = z0/z_R (360 nokta, en büyük artık {artik:.1e})", artik < 1e-10)
    A = 2.0                                               # s = 1 için kutunun analitik sınırları
    g1 = replace(ref, z0=zR)
    kontrol("s = 1: maks. Θ_ed = c = (1 + √2)/2, L = (A − √A)·z_R'de",
            gsm_etkin_parametreler((A - math.sqrt(A)) * zR, g1)[0], C_ALAN, 1e-9)
    kontrol("s = 1: min. Θ_ed = 1 − c, L = (A + √A)·z_R'de",
            gsm_etkin_parametreler((A + math.sqrt(A)) * zR, g1)[0], 1 - C_ALAN, 1e-9)
    kontrol("s = 1: maks. Λ_ed/M² = c, L = √A·z_R'de",
            gsm_etkin_parametreler(math.sqrt(A) * zR, g1)[1] / ref.M2, C_ALAN, 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tutarli = True
        for s_ in (-1.0, 0.5, 1.0, 2.0, 3000.0 / zR):
            g_s = replace(ref, z0=s_ * zR)
            for L in np.geomspace(1.0, 2e4, 20):
                r = hesapla(float(L), g_s)
                degerler = [r[a] for a in ("sI2_K", "sI2_i", "I_sicak_K", "I_sicak_i")]
                gercel = all(isinstance(v, float) for v in degerler) and math.isfinite(r["I_LT0"])
                if calkanti_alani(r["Theta"], r["Lambda"], ref.M2) == "disinda":
                    tutarli &= gercel and all(math.isnan(v) for v in degerler)
                else:
                    tutarli &= gercel and all(math.isfinite(v) for v in degerler)
        dogru_mu("z0/z_R ∈ {−1, ½, 1, 2, 34.8}, L = 1 m–20 km (100 nokta): kutu içi sonlu, dışı NaN", tutarli)
        dogru_mu("z0 = −z_R (ıraksak), L = 1 m–20 km: tümü doğrulanmış bölgede",
                 all(calkanti_alani(*gsm_etkin_parametreler(L, replace(ref, z0=-zR))[:2], ref.M2)
                     == "dogrulanmis" for L in np.geomspace(1.0, 2e4, 20)))
        r = hesapla(6000.0, replace(ref, z0=2 * zR))
        dogru_mu("z0 = 2·z_R, L = 6 km (Θ_ed ≈ −0.03): ekstrapolasyonla sonlu", math.isfinite(r["I_sicak_K"]))
        r = hesapla(3000.0, replace(ref, z0=3000.0))
        dogru_mu("z0 = 3 km, L = 3 km (odak, Λ_ed/M² ≈ 35): NaN, ortalama yoğunluk sonlu",
                 math.isnan(r["sI2_K"]) and math.isfinite(r["I_LT0"]))

    print("12) SciPy hyp2f1 öz-kontrolü, uzak alan |z| ≈ 1 bölgesi (mpmath, 30 basamak)")
    try:
        import mpmath as mp
    except ImportError:
        print("  [ATLANDI] mpmath kurulu değil (pip install mpmath)")
    else:
        mp.mp.dps = 30
        for Th, La in ((2.07e-4, 0.0288), (7.39e-3, 0.171)):
            F = mp.hyp2f1(-mp.mpf(5) / 6, mp.mpf(11) / 6, mp.mpf(17) / 6, mp.mpc(1 - Th, La))
            sB2_mp = float(3.86 * ((mp.expjpi(mp.mpf(5) / 12) * F).real
                                   - mp.mpf(11) / 16 * mp.mpf(La)**(mp.mpf(5) / 6)))
            kontrol(f"σ_B²/σ_R² (Θ = {Th:g}, Λ = {La:g})", huzme_rytov_varyansi(Th, La, 1.0), sB2_mp, 1e-10)

    print("13) Radyal bileşenli sıcak nokta: gruplu FFT ↔ yarı-analitik kuyruk integrali P(h > q)")
    from scipy.special import gammaincc

    def kuyruk_ref(q, a0, b, bp, Cr, nu=500, nt=8000):
        """P(h > q) = ∫₀¹du ∫ p_lnY(t)·Q(α(z), α(z)·q·e^(−z−t)) dt,  z = ln(u)/β_p (u ~ U(0,1), kesin)."""
        u, wu = np.polynomial.legendre.leggauss(nu)
        u, wu = (u + 1) / 2, wu / 2
        z = np.log(u) / bp
        aZ = 1 / (1 / a0 + Cr * (-z) / 2)
        t = np.linspace(-30.0, 7.0, nt)
        pY = np.exp(b * math.log(b) + b * t - b * np.exp(t) - math.lgamma(b))
        Q = gammaincc(aZ[:, None], aZ[:, None] * q * np.exp(-z[:, None] - t[None, :]))
        return float(wu @ (Q @ pY) * (t[1] - t[0]))

    for ad, a, b, bp, Cr in (("6 km benzeri", 2.30, 1.14, 0.997, 1.155), ("güçlü radyal", 3.0, 2.0, 0.5, 8.0),
                             ("zayıf", 400.0, 300.0, 1.2, 0.05)):
        q = sicak_nokta_carpani(a, b, bp, 1e-3, Cr)
        kontrol(f"{ad}: P(h > q_FFT = {q:.4g})", kuyruk_ref(q, a, b, bp, Cr), 1e-3, 0.01)

    print("14) Dalga yapı fonksiyonu ve AO parametreleri: iki asimptotik sınır ve kitap bağıntıları")
    L, k = 2000.0, dalga_sayisi(ref)
    C = ref.Cn2 * k**2 * L
    g_K = replace(ref, l0=1e-9)                       # Kolmogorov sınırı (κ_l → ∞)
    for dalga, w in (("duzlem", 1.0), ("kuresel", 3 / 8)):
        for ad, hedef in (("ρ0", 2.0), ("r0", 6.88)):
            kontrol(f"{ad}, {dalga}, l0 → 0 ↔ (D_KOLM·w·Cn²k²L/{hedef:g})^(−3/5)", yapi_yaricapi(L, g_K, dalga, hedef),
                    (D_KOLM * w * C / hedef)**(-3 / 5), 1e-6)
    print("     bilgi: katsayılar ρ0: 1.457 | 0.546, r0: 0.4235 | 0.1588 (kitap AP 6.64, 6.71: 1.46 | 0.55; r0: 0.423 | 0.16)")
    rho = 1e-4 * ref.l0                               # ρ ≪ l0: D → A·ρ², A = π²·0.033·Σ c_j·Γ(1+s_j)·κ_l^(1/3)·Cn²k²L
    A = math.pi**2 * 0.033 * sum(c * math.gamma(1 + s) for s, c in SPEKTRUM_TERIMLERI) * (3.3 / ref.l0)**(1 / 3) * C
    kontrol("ρ ≪ l0, düzlem: D/ρ² ↔ A", yapi_fonksiyonu(rho, L, ref, "duzlem") / rho**2, A, 1e-4)
    kontrol("ρ ≪ l0, küresel: D/ρ² ↔ A/3", yapi_fonksiyonu(rho, L, ref, "kuresel") / rho**2, A / 3, 1e-4)
    p_K = koherans_parametreleri(L, g_K)
    kontrol("θ0 = 0.314·r0,sp/L ↔ AP (14.37) [2.91·k²Cn²·(3/8)·L^(8/3)]^(−3/5)", p_K["theta0"],
            (2.91 * k**2 * ref.Cn2 * 3 / 8 * L**(8 / 3))**(-3 / 5), 5e-3)
    kontrol("f_G = 0.427·V/r0,pl ↔ Greenwood integrali [0.102·k²Cn²·V^(5/3)·L]^(3/5)", p_K["fG_pl"],
            (0.102 * k**2 * ref.Cn2 * ref.V_dik**(5 / 3) * L)**(3 / 5), 5e-3)
    kontrol("f_G·τ0 = 0.134", p_K["fG_sp"] * p_K["tau0_sp"], 0.134, 1e-3)
    try:
        import mpmath as mp
    except ImportError:
        print("  [ATLANDI] mpmath kurulu değil: D(ρ)'nun doğrudan Bessel integraliyle karşılaştırması")
    else:
        mp.mp.dps = 30                                # 20 basamak referansı 2e-5 kadar saptırır
        kl, rho = 3.3 / ref.l0, ref.l0

        def kPhi(kap):                                # κ·Φn(κ)·[1 − J0(κρ)], değiştirilmiş spektrum, L0 = ∞
            return (0.033 * ref.Cn2 * (1 + 1.802 * kap / kl - 0.254 * (kap / kl)**(mp.mpf(7) / 6))
                    * mp.exp(-(kap / kl)**2) * kap**(mp.mpf(-8) / 3) * (1 - mp.besselj(0, kap * rho)))

        kesit = [mp.mpf(0)] + [j * mp.pi / rho for j in range(1, 40)] + [mp.inf]
        kontrol("D(ρ = l0), düzlem: kapalı biçim ↔ AP (6.58) Bessel integrali (mpmath)",
                yapi_fonksiyonu(rho, L, ref, "duzlem"), float(8 * mp.pi**2 * k**2 * L * mp.quad(kPhi, kesit)), 1e-5)

    print("15) Işın gezinmesi (AP 7.63): kitabın özel durumları ve rapor değerleri")
    g_z = replace(ref, Cn2=1e-22)                     # zayıf dalgalanma: türbülans genişlemesi ihmal edilebilir
    L = 2000.0
    k0W0 = 2 * math.pi / ref.L0 * ref.W0
    kontrol("kolime, zayıf ↔ AP (6.97): (7.25/3)·Cn²L³W0^(−1/3)·[1 − (κ0²W0²/(1 + κ0²W0²))^(1/6)]",
            isin_gezinmesi(L, g_z), 7.25 / 3 * g_z.Cn2 * L**3 * ref.W0**(-1 / 3)
            * (1 - (k0W0**2 / (1 + k0W0**2))**(1 / 6)), 1e-6)
    zR = rayleigh_menzili(ref)
    g_o = replace(g_z, z0=(L - math.sqrt(L**2 - 4 * zR**2)) / 2, L0=1e15)   # F0 = L: hedefe odaklı, κ0 → 0
    Wc2, Th0, _ = cikis_parametreleri(L, g_o)
    kontrol(f"odaklı (Θ0 = {Th0:.0e}), κ0 → 0 ↔ AP (6.96): 7.25·(3/8)·Cn²L³W_c^(−1/3)", isin_gezinmesi(L, g_o),
            7.25 * 3 / 8 * g_o.Cn2 * L**3 * Wc2**(-1 / 6), 1e-5)
    kontrol("6 km, varsayılan: √⟨r_c²⟩ AP 7.63 [cm] ↔ rapor Rev. 3", 100 * math.sqrt(isin_gezinmesi(6000.0, ref)),
            12.563, 1e-3)
    kontrol("6 km, varsayılan: √⟨r_c²⟩ kırınımlı tam filtre [cm] ↔ rapor Rev. 3",
            100 * math.sqrt(isin_gezinmesi(6000.0, ref, kirinim=True)), 9.785, 1e-3)

    print("16) PWM darbe enerjileri: H_darbe = ⟨I⟩·t_on, H_sıcak = I_sıcak·t_on; CW'de tanımsız (NaN)")
    g_p = replace(ref, pwm_D=0.5, pwm_f=1000.0)       # t_on = 0.5 ms
    r = hesapla(1000.0, g_p)
    kontrol("H_darbe = ⟨I⟩ açık · t_on (1 km)", r["H_darbe"], r["I_ort"] * 5e-4, 1e-12)
    kontrol("H_sıcak(l0) = I_sıcak(l0) · t_on (1 km)", r["H_sicak_i"], r["I_sicak_i"] * 5e-4, 1e-12)
    kontrol("H_sıcak(l0) / H_darbe = I_sıcak(l0) / ⟨I⟩", r["H_sicak_i"] / r["H_darbe"], r["I_sicak_i"] / r["I_ort"], 1e-12)
    r = hesapla(1000.0, ref)
    dogru_mu("CW'de H_darbe ve H_sıcak tanımsız (NaN)", all(math.isnan(r[a]) for a in ("H_darbe", "H_sicak_K", "H_sicak_i")))

    # ---- 17–19: SAYISAL SAĞLAMLIK (Rev. 3.2) — iki yakın sayının farkı olan nicelikler ----
    print("17) Işın gezinmesi, sayısal sağlamlık: iptalsiz çekirdek ve uç uzak-alan hüzmeleri")
    c0 = (ref.L0 / (2 * math.pi))**2
    kontrol("iptalsiz çekirdek ↔ doğrudan fark (W² = κ0⁻², olağan bölge)", _gezinme_cekirdegi(c0, c0),
            c0**(-1 / 6) - (2 * c0)**(-1 / 6), 1e-13)
    # Başvuru değerleri: mpmath (50 basamak), s = 1 − ξ değişkeninde, verici ucu ve odak çevresinde ikili kırılma
    # noktalarıyla. Rev. 3.1 bu vakalarda yanlıştı: kırınımlı filtrede ⟨r_c²⟩ < 0 ("math domain error") ya da %75 düşük.
    for ad, d, L, ust, alt in (
            ("CO₂ uzak alan (Λ0 ≈ 10⁵), z0 = 0", dict(dalga_boyu=10.6e-6, M2=50.0, W0=0.196e-3, z0=0.0, Cn2=1e-15, L0=0.118),
             2000.0, 1.7229909527984883e-4, 1.466131843079378e-9),
            ("odak vericiden 2.6 mm ötede", dict(dalga_boyu=10.6e-6, M2=60.0, W0=0.43e-3, z0=2.6e-3, Cn2=1e-19, l0=2e-4,
                                                 L0=0.08), 35000.0, 9.5085627294354822e-11, 7.5471724842816371e-11),
            ("ıraksak, z0 = −9 mm", dict(dalga_boyu=455e-9, M2=10.0, W0=0.19e-3, z0=-9e-3, Cn2=3e-17, l0=1e-3, L0=1.5e-3),
             20000.0, 1.5986042716184061e-8, 7.1319594564565847e-9)):
        g_u = replace(ref, **d)
        with warnings.catch_warnings(record=True) as uyari:
            warnings.simplefilter("always")
            kontrol(f"{ad}, L = {L / 1000:g} km, üst ⟨r_c²⟩ ↔ mpmath", isin_gezinmesi(L, g_u), ust, 1e-10)
            kontrol(f"{ad}, L = {L / 1000:g} km, kırınımlı ⟨r_c²⟩ ↔ mpmath", isin_gezinmesi(L, g_u, kirinim=True), alt, 1e-10)
        dogru_mu(f"{ad}: uyarı yok", not uyari)

    print("18) Yapı fonksiyonu, küçük argüman: 1 − ₁F₁(s; 1; −x) iptalsiz (Rev. 3.1'deki IntegrationWarning)")
    try:
        import mpmath as mp
    except ImportError:
        print("  [ATLANDI] mpmath kurulu değil: 1 − ₁F₁'in 30 basamaklı karşılaştırması")
    else:
        mp.mp.dps = 30
        enb = 0.0
        for s, _ in SPEKTRUM_TERIMLERI:
            for x in (1e-12, 1e-6, 1e-3, 0.1, 0.49, 0.5, 2.0, 50.0, 1e4):
                kesin = float(1 - mp.hyp1f1(s, 1, -x))
                enb = max(enb, abs(bir_eksi_hyp1f1(s, x) - kesin) / abs(kesin))
        dogru_mu(f"bir_eksi_hyp1f1 ↔ mpmath, x = 10⁻¹²…10⁴ (27 nokta, en büyük göreli hata {enb:.1e})", enb < 1e-13)
    g_w = replace(ref, W0=1e-3, Cn2=1e-12, sigma_jit=50e-6)   # Rev. 3.1'in 3 ve 6 km'de IntegrationWarning verdiği girdi
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            for L in (100.0, 1000.0, 3000.0, 6000.0):
                koherans_parametreleri(L, g_w)
            uyarisiz = True
        except integrate.IntegrationWarning:
            uyarisiz = False
    dogru_mu("W0 = 1 mm, Cn² = 10⁻¹², L = 0.1–6 km: koherans hesabında IntegrationWarning yok", uyarisiz)

    print("19) σ_G² ve σ²_lnX: iptalsiz farklar ↔ doğrudan farklar (olağan) ve mpmath (uç)")
    p_, a_ = 2.0, 0.7                                 # olağan bölge: doğrudan fark iptalsizdir
    for s, _ in SPEKTRUM_TERIMLERI:
        u = a_ / p_
        kontrol(f"σ_G² köşeli parantezi, s = {s:.3g}, a/p = 0.35", p_**-s * (2 * math.sin(s * math.atan(u) / 2)**2
                - math.cos(s * math.atan(u)) * math.expm1(-s / 2 * math.log1p(u * u))),
                p_**-s - (complex(p_, a_)**-s).real, 1e-13)
    Th, La, _ = gsm_etkin_parametreler(2000.0, ref)
    sR2 = rytov_varyansi(2000.0, ref)
    Ql = 10.89 * 2000.0 / (dalga_sayisi(ref) * ref.l0**2)
    Q0 = 64 * math.pi**2 * 2000.0 / (dalga_sayisi(ref) * ref.L0**2)
    Tb = 1 - Th
    cc = 1 / 3 - Tb / 2 + Tb**2 / 5
    etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2) + 0.47 * sR2 * Ql**(1 / 6) * (cc / (1 + 2.20 * Tb))**(6 / 7))

    def F(eta):                                       # (9.108)/(9.110), Rev. 3.1'deki doğrudan biçim
        rr = eta / (eta + Ql)
        return 0.49 * sR2 * cc * (eta * Ql / (eta + Ql))**(7 / 6) * (1 + 1.75 * rr**0.5 - 0.25 * rr**(7 / 12))

    kontrol("σ²_lnX (l0,L0), 2 km varsayılan: iptalsiz ↔ doğrudan F(η_X) − F(η_X·Q0/(η_X + Q0))",
            log_varyanslar_ic_dis_olcek(Th, La, sR2, 2000.0, ref)[0], F(etaX) - F(etaX * Q0 / (etaX + Q0)), 1e-12)
    try:
        import mpmath as mp
    except ImportError:
        print("  [ATLANDI] mpmath kurulu değil: uç durum karşılaştırmaları")
    else:
        mp.mp.dps = 40
        enb = 0.0
        for p_, a_ in ((1e3, 0.25), (1e5, 0.1), (31.6, 1e-6)):    # Q_l ≪ 1: a/p ≪ 1, doğrudan fark basamak kaybeder
            for s, _ in SPEKTRUM_TERIMLERI:
                u = a_ / p_
                yeni = p_**-s * (2 * math.sin(s * math.atan(u) / 2)**2 - math.cos(s * math.atan(u))
                                 * math.expm1(-s / 2 * math.log1p(u * u)))
                kesin = float(mp.mpf(p_)**(-mp.mpf(s)) - mp.re(mp.mpc(p_, a_)**(-mp.mpf(s))))
                enb = max(enb, abs(yeni - kesin) / abs(kesin))
        dogru_mu(f"σ_G² köşeli parantezi, a/p = 3·10⁻⁸…2.5·10⁻⁴ ↔ mpmath (en büyük göreli hata {enb:.1e})", enb < 1e-12)
        g_L, L = replace(ref, Cn2=1e-9, l0=1e-3, L0=3e-3), 50000.0   # Q0 ≫ η_X: güçlü türbülans, küçük dış ölçek
        Th, La, _ = gsm_etkin_parametreler(L, g_L)
        sR2 = rytov_varyansi(L, g_L)
        k = dalga_sayisi(g_L)
        Ql = 10.89 * L / (k * g_L.l0**2)
        Q0 = 64 * math.pi**2 * L / (k * g_L.L0**2)
        Tb = 1 - Th
        cc = 1 / 3 - Tb / 2 + Tb**2 / 5
        etaX = 1 / (0.38 / (1 - 3.21 * Tb + 5.29 * Tb**2) + 0.47 * sR2 * Ql**(1 / 6) * (cc / (1 + 2.20 * Tb))**(6 / 7))

        def F_mp(eta):
            eta, q = mp.mpf(eta), mp.mpf(Ql)
            rr = eta / (eta + q)
            return (0.49 * mp.mpf(sR2) * mp.mpf(cc) * (eta * q / (eta + q))**(mp.mpf(7) / 6)
                    * (1 + mp.mpf("1.75") * mp.sqrt(rr) - mp.mpf("0.25") * rr**(mp.mpf(7) / 12)))

        e2 = mp.mpf(etaX) * mp.mpf(Q0) / (mp.mpf(etaX) + mp.mpf(Q0))
        kontrol(f"σ²_lnX, Cn² = 10⁻⁹, L0 = 3 mm, 50 km (Q0/η_X = {Q0 / etaX:.0e}; Rev. 3.1'de hata 3·10⁻⁴) ↔ mpmath",
                log_varyanslar_ic_dis_olcek(Th, La, sR2, L, g_L)[0], float(F_mp(etaX) - F_mp(e2)), 1e-12)

    print("20) Sıcak nokta niceliği hesap aralığının dışında: hesapla() durmaz, o modelin sıcak noktası NaN + uyarı")
    try:                                              # düşük düzey işlevin sözleşmesi aynı: RuntimeError
        sicak_nokta_carpani(10.0, 10.0, 1e-3, 0.1)
        hata_verdi = False
    except RuntimeError:
        hata_verdi = True
    dogru_mu("sicak_nokta_carpani(α = β = 10, β_p = 10⁻³, p = 0.1): RuntimeError (q < e⁻⁹⁰)", hata_verdi)
    g_j = replace(ref, sigma_jit=1.6e-3, p_asim=0.1)  # titreşim hüzmeden çok büyük (β_p ≪ 1); Rev. 3.1 burada durur
    r_j = None
    with warnings.catch_warnings(record=True) as uyari:
        warnings.simplefilter("always")
        try:
            r_j = hesapla(2000.0, g_j)
        except RuntimeError:
            pass
    dogru_mu("σ_jit = 1.6 mrad, p = 0.1, L = 2 km: hesapla() istisnasız döner", r_j is not None)
    if r_j is not None:
        dogru_mu("iki modelin sıcak noktası NaN ve iki uyarı", math.isnan(r_j["I_sicak_K"]) and math.isnan(r_j["I_sicak_i"])
                 and sum("hesap aralığının dışında" in str(u.message) for u in uyari) == 2)
        dogru_mu("öteki çıktılar sonlu (W_LT, ⟨I⟩, σ_I², ρ0, r0, ⟨r_c²⟩)",
                 all(math.isfinite(r_j[a]) for a in ("W_LT", "I_ort", "sI2_K", "sI2_i", "rho0_sp", "r0_pl", "rc_ust", "rc_alt")))

    print("21) Sıcak nokta, titreşim hüzmeden çok büyük (β_p ≪ 1, p = 10⁻²): tek grup sınaması ↔ yarı-analitik kuyruk")

    def kuyruk_z(q, a0, b, bp, Cr, nz=1000, nt=1500):
        """P(h > q) = ∫ β_p·e^(β_p·z)·P(X_α(z)·Y > q·e^(−z)) dz, z = ln h_p ∈ [−60, 0]. β_p ≪ 1'de h_p'nin kütlesi z
        ekseninde neredeyse düzgün yayıldığından test 13'teki u-integrali yerine düzgün z ızgarası kullanılır."""
        z = np.linspace(-60.0, 0.0, nz)
        wz = bp * np.exp(bp * z) * (z[1] - z[0])
        wz[[0, -1]] *= 0.5
        aZ = 1 / (1 / a0 + Cr * (-z) / 2)
        t = np.linspace(-30.0, 7.0, nt)
        pY = np.exp(b * math.log(b) + b * t - b * np.exp(t) - math.lgamma(b)) * (t[1] - t[0])
        return float(wz @ (gammaincc(aZ[:, None], aZ[:, None] * q * np.exp(-z[:, None] - t[None, :])) @ pY))

    for ad, a, b, bp, Cr, eski in (("α = 1.5, Cr = 2.6, β_p = 0.003", 1.5, 1.05, 0.003, 2.6, 43),
                                   ("α = 0.6, Cr = 5, β_p = 0.006", 0.6, 1.0, 0.006, 5.0, 13)):
        q = sicak_nokta_carpani(a, b, bp, 1e-2, Cr)
        kontrol(f"{ad}: P(h > q_FFT = {q:.4g}) (Rev. 3.1'in tek grubu q'yu %{eski} düşük veriyordu)",
                kuyruk_z(q, a, b, bp, Cr), 1e-2, 0.01)
    gecer = all(_tek_grup_katki_ln(math.log(sicak_nokta_carpani(a, b, bp, 1e-3, Cr)), a, b, bp, Cr, 2e-3)
                <= math.log(SICAK_TEK_GRUP_ESIGI * 1e-3)
                for a, b, bp, Cr in ((2.30, 1.14, 0.997, 1.155), (3.0, 2.0, 0.5, 8.0), (400.0, 300.0, 1.2, 0.05)))
    dogru_mu("test 13'ün üç vakasında tek grup sınaması geçer: ikinci geçiş yok, sonuç Rev. 3.1 ile aynı", gecer)

    print(f"\nSonuç: {sum(gecti)}/{len(gecti)} test geçti.")
    return all(gecti)


# =============================================================================
# 10. ANA PROGRAM
# =============================================================================
def main(g=None):
    """Raporu verilen girdilerle üretir. g: Girdiler nesnesi (verilmezse varsayılanlar).
    CW tablosu her zaman aynı girdilerle (D = 1) hesaplanır; girdi PWM ise (f > 0) PWM tablosu
    kullanıcının D ve f değerleriyle ayrıca verilir."""
    g = Girdiler() if g is None else g
    girdileri_dogrula(g)
    g_cw = replace(g, pwm_D=1.0, pwm_f=0.0)                  # aynı girdilerle CW karşılaştırması
    sonuc_cw = [hesapla(L, g_cw) for L in g.mesafeler]
    sonuc_pwm = [hesapla(L, g) for L in g.mesafeler] if g.pwm_f > 0 else None

    rapor_basligi(g)
    tablo_huzme_ve_turbulans(sonuc_cw)
    tablo_guc_yogunlugu(sonuc_cw, "CW", g_cw)
    if sonuc_pwm is not None:
        tablo_guc_yogunlugu(sonuc_pwm, f"PWM (D = {g.pwm_D:.0%}, f = {g.pwm_f:g} Hz)", g)
    tablo_koherans_ao(sonuc_cw)                              # sürüşten bağımsız
    tablo_gezinme_takip(sonuc_cw)

    yollar = grafikleri_ciz(g)
    for yol in yollar:
        print(f"  Grafik kaydedildi: {os.path.abspath(yol)}")
    try:                                                     # Jupyter'de grafikleri satır içi göster
        from IPython import get_ipython
        from IPython.display import Image, display
        if get_ipython() is not None:
            for yol in yollar:
                display(Image(filename=yol))
    except ImportError:
        pass


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        sys.exit(0 if dogrulama_testleri() else 1)

    # ======================== GİRDİLER (değerleri buradan değiştirin) ========================
    girdiler = Girdiler(
        dalga_boyu=455e-9,     # λ [m]
        P0=20.0,               # CW çıkış gücü [W], kolimatör çıkışında ölçülen
        M2=2.0,                # M² [-] (ölçülen, x = y)
        W0=5e-3,               # bel yarıçapı, D4σ/2 [m]                      ← M² raporundan girin
        z0=0.0,                # bel konumu, çıkışa göre, yayılım yönünde + [m] ← M² raporundan girin
        pwm_D=1.0,             # doluluk oranı [0–1]; CW için 1
        pwm_f=0.0,             # PWM frekansı [Hz], 0–2000; CW için 0
        Cn2=1e-14,             # kırılma indisi yapı parametresi [m^(−2/3)]
        l0=5e-3,               # iç ölçek [m]
        L0=10.0,               # dış ölçek [m]
        V_dik=5.0,             # hüzmeye dik rüzgâr hızı [m/s]
        T_1km=0.85,            # 1 km yol için geçirgenlik [-]
        sigma_jit=50e-6,       # yönlendirme titreşimi, radyal toplam RMS [rad]
        p_asim=1e-3,           # sıcak nokta aşılma olasılığı [-]
        mesafeler=(100, 1000, 2000, 3000, 4000, 5000, 6000),   # tablo menzilleri [m]
    )
    main(girdiler)
