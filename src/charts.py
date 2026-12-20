"""Komponen visualisasi klinis CardiovascularScreen (Warm Neutral + Cardiac Crimson)."""

from __future__ import annotations

import html
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WARNA_AKSEN = "#9F1239"
WARNA_PROTEKTIF = "#0F766E"
WARNA_PENDORONG = "#9F1239"
WARNA_SUMBU_NOL = "#D4D4D8"
WARNA_BORDER = "#E4E4E7"
WARNA_TEKS_UTAMA = "#09090B"
WARNA_TEKS_SEKUNDER = "#52525B"

_WARNA_ZONA: dict[str, tuple[str, str, str]] = {
    "rendah": ("#065F46", "#ECFDF5", "#A7F3D0"),
    "sedang": ("#92400E", "#FFFBEB", "#FDE68A"),
    "tinggi": ("#991B1B", "#FEF2F2", "#FECACA"),
}

_LABEL_SHAP_GLOBAL_ID: dict[str, str] = {
    "Sex_Male": "Jenis Kelamin: Laki-laki",
    "ChestScan_Yes": "Riwayat CT / Chest Scan: Ya",
    "HadAngina_Yes": "Riwayat Angina / Koroner: Ya",
    "GeneralHealth_Excellent": "Kesehatan Umum: Sangat Baik Sekali",
    "GeneralHealth_Very good": "Kesehatan Umum: Sangat Baik",
    "GeneralHealth_Good": "Kesehatan Umum: Baik",
    "GeneralHealth_Fair": "Kesehatan Umum: Cukup",
    "GeneralHealth_Poor": "Kesehatan Umum: Buruk",
    "RemovedTeeth_None of them": "Cabut Gigi: Tidak Ada",
    "RemovedTeeth_1 to 5": "Cabut Gigi: 1-5 Gigi",
    "RemovedTeeth_6 or more, but not all": "Cabut Gigi: 6+ Gigi",
    "RemovedTeeth_All": "Cabut Gigi: Semua",
    "AgeCategory_Age 80 or older": "Usia: 80+ tahun",
    "AgeCategory_Age 75 to 79": "Usia: 75-79 tahun",
    "AgeCategory_Age 70 to 74": "Usia: 70-74 tahun",
    "AgeCategory_Age 65 to 69": "Usia: 65-69 tahun",
    "AgeCategory_Age 60 to 64": "Usia: 60-64 tahun",
    "AgeCategory_Age 55 to 59": "Usia: 55-59 tahun",
    "AgeCategory_Age 50 to 54": "Usia: 50-54 tahun",
    "AgeCategory_Age 45 to 49": "Usia: 45-49 tahun",
    "AgeCategory_Age 40 to 44": "Usia: 40-44 tahun",
    "AgeCategory_Age 35 to 39": "Usia: 35-39 tahun",
    "AgeCategory_Age 30 to 34": "Usia: 30-34 tahun",
    "AgeCategory_Age 25 to 29": "Usia: 25-29 tahun",
    "AgeCategory_Age 18 to 24": "Usia: 18-24 tahun",
    "SmokerStatus_Never smoked": "Status Merokok: Tidak Pernah",
    "SmokerStatus_Former smoker": "Status Merokok: Mantan Perokok",
    "HadStroke_Yes": "Riwayat Stroke: Ya",
    "AlcoholDrinkers_Yes": "Konsumsi Alkohol: Ya",
    "PneumoVaxEver_Yes": "Vaksin Pneumonia: Pernah",
    "DifficultyWalking_Yes": "Kesulitan Berjalan: Ya",
    "HadDiabetes_Yes": "Riwayat Diabetes: Ya",
    "HadDiabetes_No": "Riwayat Diabetes: Tidak",
    "HadArthritis_Yes": "Radang Sendi: Ya",
    "HadCOPD_Yes": "Riwayat PPOK / COPD: Ya",
    "PhysicalHealthDays": "Hari Sakit Fisik (30 Hari)",
}


def rapikan_html(teks: str) -> str:
    """Menghapus indentasi dan baris kosong agar HTML dirender utuh di Streamlit."""
    return "\n".join(baris.strip() for baris in teks.splitlines() if baris.strip())


def potong_label_shap(teks: str, maks_karakter: int = 34) -> str:
    """Memotong label panjang untuk sumbu Y grafik matplotlib."""
    teks_bersih = " ".join(str(teks).split())
    if len(teks_bersih) <= maks_karakter:
        return teks_bersih
    return f"{teks_bersih[: maks_karakter - 1].rstrip()}..."


def format_nama_fitur_global(nama_fitur: str) -> str:
    """Mengubah nama fitur encoded menjadi label klinis terbaca utuh."""
    if nama_fitur in _LABEL_SHAP_GLOBAL_ID:
        return _LABEL_SHAP_GLOBAL_ID[nama_fitur]
    return (
        nama_fitur.replace("_Yes", ": Ya")
        .replace("_No", ": Tidak")
        .replace("_", " ")
    )


def _badge_zona(label: str, kode_zona: str) -> str:
    """Badge status klinis dengan kontras WCAG AA terverifikasi (>= 6.8:1)."""
    teks_c, bg_c, border_c = _WARNA_ZONA.get(kode_zona, ("#09090B", "#F4F4F5", "#E4E4E7"))
    return (
        f'<span style="display:inline-flex; align-items:center; padding:3px 9px; '
        f"border-radius:6px; background:{bg_c}; border:1px solid {border_c}; "
        f'font-size:11.5px; font-weight:600; color:{teks_c}; white-space:nowrap;">'
        f"{html.escape(label)}</span>"
    )


def buat_strip_kpi(items: list[tuple[str, str, str]]) -> str:
    """Merender 4 kartu KPI sejajar bergaya shadcn/ui tanpa ikon pastel dekoratif.

    Setiap item berbentuk (label, nilai, keterangan_singkat).
    """
    kartu_html = []
    for label, nilai, meta in items:
        kartu_html.append(
            '<div class="cs-kpi-card">'
            f'<div class="cs-kpi-label">{html.escape(label)}</div>'
            f'<div class="cs-kpi-value">{html.escape(nilai)}</div>'
            f'<div class="cs-kpi-meta">{html.escape(meta)}</div>'
            "</div>"
        )
    return rapikan_html(f'<div class="cs-kpi-grid">{"".join(kartu_html)}</div>')


def buat_html_shap_global_bar(
    df_shap_global: pd.DataFrame,
    jumlah_fitur: int = 10,
) -> str:
    """Merender horizontal bar chart SHAP global tanpa label terpotong atau hover-only."""
    df_top = df_shap_global.head(jumlah_fitur).copy()
    if len(df_top) == 0:
        return rapikan_html(
            '<div style="font-size:13px; color:#52525B;">Data SHAP belum tersedia.</div>'
        )

    nilai_maks = max(float(df_top["Mean_Abs_SHAP"].max()), 1e-6)
    baris_items: list[str] = []
    for idx, (_, row) in enumerate(df_top.iterrows(), start=1):
        nama_raw = str(row["Fitur"])
        label = html.escape(format_nama_fitur_global(nama_raw))
        nilai = float(row["Mean_Abs_SHAP"])
        lebar = min(100.0, max(2.0, (nilai / nilai_maks) * 100.0))
        dominan = nilai > 0.020
        warna_bar = WARNA_AKSEN if dominan else "#71717A"
        bobot_teks = "600" if dominan else "500"

        baris_items.append(
            '<div style="display:grid; grid-template-columns:22px minmax(145px, 46%) 1fr 64px; '
            'align-items:center; gap:10px; padding:6px 0; border-bottom:1px solid #F4F4F5;">'
            f'<span class="num-val" style="font-size:11.5px; color:#52525B;">{idx:02d}</span>'
            f'<span title="{html.escape(nama_raw)}" style="font-size:12.5px; font-weight:{bobot_teks}; '
            f'color:#09090B; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{label}</span>'
            '<div style="height:8px; background:#F4F4F5; border-radius:4px; overflow:hidden;">'
            f'<div style="height:100%; width:{lebar:.1f}%; background:{warna_bar}; border-radius:4px;"></div>'
            "</div>"
            f'<span class="num-val" style="text-align:right; font-size:12px; font-weight:{bobot_teks}; '
            f'color:#09090B;">{nilai:.5f}</span>'
            "</div>"
        )

    legenda = (
        '<div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap; '
        'margin-bottom:8px; font-size:12px; color:#52525B;">'
        '<span style="display:inline-flex; align-items:center; gap:6px;">'
        f'<span style="width:10px; height:10px; border-radius:2px; background:{WARNA_AKSEN}; '
        'display:inline-block;"></span>Dominan (&gt; 0.020)</span>'
        '<span style="display:inline-flex; align-items:center; gap:6px;">'
        '<span style="width:10px; height:10px; border-radius:2px; background:#71717A; '
        'display:inline-block;"></span>Pendukung (&le; 0.020)</span>'
        "</div>"
    )
    return rapikan_html(f"<div>{legenda}{''.join(baris_items)}</div>")


def buat_html_donut_deteksi(
    skenario: dict[str, Any],
    judul: str = "Deteksi Skrining Medis (t = 0.37)",
) -> str:
    """Merender kartu donut TP vs FN beserta rincian 4 sel confusion matrix."""
    keliling = 414.69
    tp = int(skenario["tp"])
    fn = int(skenario["fn"])
    tn = int(skenario["tn"])
    fp = int(skenario["fp"])

    total_pos = max(tp + fn, 1)
    total_neg = max(tn + fp, 1)
    total_uji = tp + fn + tn + fp

    rec_pct = (tp / total_pos) * 100.0
    fn_pct = (fn / total_pos) * 100.0
    spec_pct = (tn / total_neg) * 100.0
    fpr_pct = (fp / total_neg) * 100.0

    p_tp = (tp / total_pos) * keliling
    p_fn = max(0.0, keliling - p_tp)
    off_fn = -p_tp

    svg_donut = (
        '<svg viewBox="0 0 180 180" width="136" height="136" '
        'style="transform:rotate(-90deg); display:block;" aria-hidden="true">'
        '<circle cx="90" cy="90" r="66" fill="none" stroke="#F4F4F5" stroke-width="16"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="{WARNA_AKSEN}" stroke-width="16" '
        f'stroke-dasharray="{p_tp:.2f} {keliling:.2f}" stroke-dashoffset="0"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="#D4D4D8" stroke-width="16" '
        f'stroke-dasharray="{p_fn:.2f} {keliling:.2f}" stroke-dashoffset="{off_fn:.2f}"></circle>'
        "</svg>"
    )

    return rapikan_html(
        f"""
        <div class="cs-card">
          <div class="cs-card-head" style="margin-bottom:10px;">
            <div>
              <div class="cs-card-title">{html.escape(judul)}</div>
              <div class="cs-card-sub">
                Proporsi deteksi pada {total_pos:,} kasus positif dari {total_uji:,} data uji
              </div>
            </div>
          </div>
          <div style="display:flex; align-items:center; justify-content:center; gap:20px;
                      flex-wrap:wrap; margin:12px 0 16px 0;">
            <div style="position:relative; width:136px; height:136px; flex-shrink:0;">
              {svg_donut}
              <div style="position:absolute; inset:0; display:flex; flex-direction:column;
                          align-items:center; justify-content:center;">
                <span class="num-val" style="font-size:19px; font-weight:700; color:#09090B;">
                  {rec_pct:.1f}%
                </span>
                <span style="font-size:11px; color:#52525B;">Recall (TP)</span>
              </div>
            </div>
            <div style="display:flex; flex-direction:column; gap:6px; font-size:12.5px;">
              <div>
                <div style="color:#52525B; font-size:11.5px;">Kasus Terdeteksi (TP)</div>
                <div class="num-val" style="font-size:16px; font-weight:600; color:#09090B;">
                  {tp:,} kasus
                </div>
              </div>
              <div>
                <div style="color:#52525B; font-size:11.5px;">Terlewat (FN)</div>
                <div class="num-val" style="font-size:15px; font-weight:600; color:#991B1B;">
                  {fn:,} kasus ({fn_pct:.1f}%)
                </div>
              </div>
            </div>
          </div>
          <div style="border-top:1px solid #E4E4E7; padding-top:10px; display:flex;
                      flex-direction:column; gap:8px; font-size:12.5px;">
            <div style="display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;">
              <span style="color:#52525B;">Specificity (TN Sehat)</span>
              <span class="num-val" style="font-weight:600; color:#09090B;">
                {spec_pct:.1f}% ({tn:,})
              </span>
            </div>
            <div style="display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;">
              <span style="color:#52525B;">False Positive (Alarm Skrining)</span>
              <span class="num-val" style="font-weight:600; color:#52525B;">
                {fpr_pct:.1f}% ({fp:,})
              </span>
            </div>
          </div>
        </div>
        """
    )


def buat_html_riwayat_skrining(riwayat: list[dict[str, Any]]) -> str:
    """Merender kartu riwayat hasil skrining pasien pada sesi aktif."""
    if not riwayat:
        return rapikan_html(
            """
            <div class="cs-card">
              <div class="cs-card-head" style="margin-bottom:8px;">
                <div>
                  <div class="cs-card-title">Riwayat Skrining Sesi Ini</div>
                  <div class="cs-card-sub">
                    Belum ada analisis pasien yang dijalankan pada sesi browser aktif.
                  </div>
                </div>
              </div>
              <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px;
                          padding:14px 16px; font-size:12.5px; color:#52525B; line-height:1.55;">
                Buka tab <strong style="color:#09090B;">Skrining Pasien</strong>, lengkapi profil
                kesehatan, lalu klik <strong style="color:#09090B;">Hitung Skor Risiko</strong>.
                Hasil skor dan pendorong SHAP utama akan tercatat otomatis di sini.
              </div>
            </div>
            """
        )

    terakhir = riwayat[0]
    badge_terakhir = _badge_zona(str(terakhir["zona_label"]), str(terakhir["zona_kode"]))

    baris_faktor: list[str] = []
    for label_f, val_f in terakhir.get("faktor_utama_2", []):
        arah_txt = "Pendorong" if val_f >= 0 else "Protektif"
        warna_val = WARNA_PENDORONG if val_f >= 0 else WARNA_PROTEKTIF
        baris_faktor.append(
            '<div style="display:flex; justify-content:space-between; align-items:center; '
            'gap:10px; padding:8px 10px; border-radius:6px; background:#FFFFFF; '
            'border:1px solid #E4E4E7;">'
            f'<span style="font-size:12px; color:#09090B; overflow-wrap:anywhere;">'
            f'{html.escape(str(label_f))} <span style="color:#52525B;">({arah_txt})</span></span>'
            f'<span class="num-val" style="font-size:12px; font-weight:600; color:{warna_val}; '
            f'white-space:nowrap;">{val_f:+.4f}</span>'
            "</div>"
        )
    blok_faktor = (
        f'<div class="cs-factor-grid">{"".join(baris_faktor)}</div>' if baris_faktor else ""
    )

    baris_tabel: list[str] = []
    for item in riwayat:
        badge_row = _badge_zona(str(item["zona_label"]), str(item["zona_kode"]))
        baris_tabel.append(
            "<tr>"
            f'<td class="num-val" style="padding:8px 10px; font-size:12px; color:#52525B; border-bottom:1px solid #F4F4F5;">{item["nomor"]}</td>'
            f'<td class="num-val" style="padding:8px 10px; font-size:12px; color:#52525B; border-bottom:1px solid #F4F4F5; white-space:nowrap;">{html.escape(item["waktu"])}</td>'
            f'<td style="padding:8px 10px; font-size:12px; color:#09090B; font-weight:500; border-bottom:1px solid #F4F4F5;">{html.escape(item["profil_ringkas"])}</td>'
            f'<td class="num-val" style="padding:8px 10px; font-size:12px; font-weight:600; color:#09090B; text-align:right; border-bottom:1px solid #F4F4F5; white-space:nowrap;">{item["skor_risiko"]:.4f}</td>'
            f'<td style="padding:8px 10px; text-align:center; border-bottom:1px solid #F4F4F5;">{badge_row}</td>'
            f'<td style="padding:8px 10px; font-size:12px; color:#52525B; border-bottom:1px solid #F4F4F5;">{html.escape(str(item["pendorong_utama"]))}</td>'
            "</tr>"
        )

    return rapikan_html(
        f"""
        <div class="cs-card">
          <div class="cs-card-head">
            <div>
              <div class="cs-card-title">Riwayat Skrining Sesi Ini ({len(riwayat)} Pasien)</div>
              <div class="cs-card-sub">Catatan tersimpan lokal pada sesi browser aktif</div>
            </div>
          </div>
          <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px;
                      padding:12px 14px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start;
                        gap:12px; flex-wrap:wrap;">
              <div>
                <div class="num-val" style="font-size:11px; color:#52525B;">
                  Pasien #{terakhir["nomor"]} ({html.escape(terakhir["waktu"])})
                </div>
                <div style="font-size:13.5px; font-weight:600; color:#09090B; margin-top:2px;">
                  {html.escape(terakhir["profil_ringkas"])}
                </div>
              </div>
              <div style="display:flex; align-items:center; gap:8px;">
                <span class="num-val" style="font-size:18px; font-weight:600; color:#09090B;">
                  {terakhir["skor_risiko"]:.4f}
                </span>
                {badge_terakhir}
              </div>
            </div>
            <div style="font-size:12.5px; color:#52525B; margin-top:6px; line-height:1.5;">
              {html.escape(terakhir["rekomendasi"])}
            </div>
            {blok_faktor}
          </div>
          <div class="cs-table-wrap">
            <table style="width:100%; border-collapse:collapse; min-width:520px;">
              <thead>
                <tr style="font-size:11.5px; font-weight:600; color:#52525B; background:#F4F4F5;">
                  <th style="text-align:left; padding:8px 10px;">No</th>
                  <th style="text-align:left; padding:8px 10px;">Jam</th>
                  <th style="text-align:left; padding:8px 10px;">Profil Pasien</th>
                  <th style="text-align:right; padding:8px 10px;">Skor</th>
                  <th style="text-align:center; padding:8px 10px;">Zona</th>
                  <th style="text-align:left; padding:8px 10px;">Pendorong Utama</th>
                </tr>
              </thead>
              <tbody>{"".join(baris_tabel)}</tbody>
            </table>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_sesi(riwayat: list[dict[str, Any]]) -> str:
    """Merender ringkasan jumlah pasien sesi aktif berdasarkan 3 zona risiko."""
    total = len(riwayat)
    jml_rendah = sum(1 for r in riwayat if r["zona_kode"] == "rendah")
    jml_sedang = sum(1 for r in riwayat if r["zona_kode"] == "sedang")
    jml_tinggi = sum(1 for r in riwayat if r["zona_kode"] == "tinggi")

    if riwayat:
        skor_akhir_txt = f"{riwayat[0]['skor_risiko']:.4f}"
        sub_skor_akhir = html.escape(riwayat[0]["zona_label"])
    else:
        skor_akhir_txt = "-"
        sub_skor_akhir = "Belum ada analisis"

    return rapikan_html(
        f"""
        <div class="cs-card">
          <div class="cs-card-head" style="margin-bottom:10px;">
            <div class="cs-card-title">Ringkasan Sesi Skrining</div>
          </div>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px;">
            <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px; padding:10px 12px;">
              <div style="font-size:11.5px; color:#52525B;">Total Diskrining</div>
              <div class="num-val" style="font-size:20px; font-weight:600; color:#09090B; margin-top:2px;">
                {total}
              </div>
            </div>
            <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px; padding:10px 12px;">
              <div style="font-size:11.5px; color:#52525B;">Skor Terakhir</div>
              <div class="num-val" style="font-size:20px; font-weight:600; color:#09090B; margin-top:2px;">
                {skor_akhir_txt}
              </div>
              <div style="font-size:11px; color:#52525B;">{sub_skor_akhir}</div>
            </div>
          </div>
          <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; text-align:center;">
            <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:8px; padding:8px;">
              <div class="num-val" style="font-size:17px; font-weight:700; color:#065F46;">{jml_rendah}</div>
              <div style="font-size:11.5px; font-weight:600; color:#065F46;">Rendah</div>
            </div>
            <div style="background:#FFFBEB; border:1px solid #FDE68A; border-radius:8px; padding:8px;">
              <div class="num-val" style="font-size:17px; font-weight:700; color:#92400E;">{jml_sedang}</div>
              <div style="font-size:11.5px; font-weight:600; color:#92400E;">Sedang</div>
            </div>
            <div style="background:#FEF2F2; border:1px solid #FECACA; border-radius:8px; padding:8px;">
              <div class="num-val" style="font-size:17px; font-weight:700; color:#991B1B;">{jml_tinggi}</div>
              <div style="font-size:11.5px; font-weight:600; color:#991B1B;">Tinggi</div>
            </div>
          </div>
        </div>
        """
    )


def buat_html_kartu_skor_risiko(
    skor_risiko: float,
    zona: dict[str, Any],
    profil_chip: str = "",
    batas_skala_maks: float = 0.70,
) -> str:
    """Merender kartu skor risiko MLP Tuned dengan skala ambang OOF."""
    thr_sedang = float(zona["threshold_sedang"])
    thr_tinggi = float(zona["threshold_tinggi"])

    persen_rendah = (thr_sedang / batas_skala_maks) * 100.0
    persen_sedang = ((thr_tinggi - thr_sedang) / batas_skala_maks) * 100.0
    persen_tinggi = max(0.0, 100.0 - persen_rendah - persen_sedang)

    posisi_skor = min(max(skor_risiko / batas_skala_maks, 0.01), 0.99) * 100.0
    posisi_thr_sedang = persen_rendah
    posisi_thr_tinggi = persen_rendah + persen_sedang

    kode_zona = str(zona.get("kode", "rendah"))
    warna_teks_zona = _WARNA_ZONA.get(kode_zona, ("#09090B", "#F4F4F5", "#E4E4E7"))[0]
    badge_zona = _badge_zona(str(zona["label"]), kode_zona)
    rekomendasi = html.escape(str(zona["rekomendasi"]))

    blok_chip = ""
    if profil_chip:
        blok_chip = (
            '<div style="display:inline-flex; padding:4px 10px; border-radius:6px; '
            "background:#F4F4F5; border:1px solid #E4E4E7; font-size:12px; "
            f'color:#52525B; margin-bottom:12px;">{html.escape(profil_chip)}</div>'
        )

    return rapikan_html(
        f"""
        <div class="cs-card">
          <div style="display:flex; justify-content:space-between; align-items:center;
                      gap:12px; margin-bottom:10px;">
            <span style="font-size:12px; font-weight:600; color:#52525B;">
              Indeks Risiko Penyakit Jantung
            </span>
            {badge_zona}
          </div>
          {blok_chip}
          <div style="display:flex; align-items:baseline; justify-content:space-between;
                      flex-wrap:wrap; gap:10px; margin-bottom:14px;">
            <div class="num-val" style="font-size:34px; font-weight:700; line-height:1.05;
                                        color:{warna_teks_zona};">
              {skor_risiko:.4f}
            </div>
            <div style="font-size:12px; color:#52525B;">
              Ambang OOF:
              <span class="num-val" style="font-weight:600; color:#09090B;">
                {thr_sedang:.2f} / {thr_tinggi:.2f}
              </span>
            </div>
          </div>
          <div style="margin:10px 0 6px 0;">
            <div style="position:relative; height:10px; width:100%; border-radius:9999px;
                        display:flex; background:#F4F4F5; border:1px solid #E4E4E7;">
              <div style="width:{persen_rendah:.2f}%; background:#A7F3D0; border-right:1.5px solid #065F46;
                          height:100%; border-radius:9999px 0 0 9999px;"></div>
              <div style="width:{persen_sedang:.2f}%; background:#FDE68A; border-right:1.5px solid #92400E;
                          height:100%;"></div>
              <div style="width:{persen_tinggi:.2f}%; background:#FECACA; height:100%;
                          border-radius:0 9999px 9999px 0;"></div>
              <div style="position:absolute; left:calc({posisi_skor:.2f}% - 5px); top:-5px;
                          width:10px; height:18px; background:#09090B; border-radius:3px;
                          border:2px solid #FFFFFF;"
                   title="Skor Pasien: {skor_risiko:.4f}"></div>
            </div>
            <div class="num-val" style="position:relative; height:20px; margin-top:6px; font-size:11px;">
              <span style="position:absolute; left:0; color:#52525B;">0.00</span>
              <span style="position:absolute; left:{posisi_thr_sedang:.2f}%; transform:translateX(-50%);
                           color:#52525B; font-weight:600;">{thr_sedang:.2f}</span>
              <span style="position:absolute; left:{posisi_thr_tinggi:.2f}%; transform:translateX(-50%);
                           color:#09090B; font-weight:600;">{thr_tinggi:.2f}</span>
              <span style="position:absolute; right:0; color:#52525B;">{batas_skala_maks:.2f}+</span>
            </div>
          </div>
          <div style="margin-top:12px; padding:11px 13px; border-radius:8px; background:#F4F4F5;
                      border:1px solid #E4E4E7; font-size:12.5px; line-height:1.55; color:#52525B;">
            <strong style="color:#09090B; display:block; margin-bottom:3px;">Rekomendasi Klinis</strong>
            {rekomendasi}
          </div>
        </div>
        """
    )


def buat_grafik_shap_lokal(df_shap_top: pd.DataFrame) -> plt.Figure:
    """Membuat diverging horizontal bar chart SHAP lokal (Crimson vs Deep Teal)."""
    df_plot = df_shap_top.iloc[::-1].copy()

    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=160, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    nilai_shap = df_plot["Nilai_SHAP"].to_numpy(dtype=float)
    label_y = [potong_label_shap(str(lbl), 36) for lbl in df_plot["Label_Fitur"]]
    warna_batang = [
        WARNA_PENDORONG if val >= 0 else WARNA_PROTEKTIF for val in nilai_shap
    ]

    posisi_y = np.arange(len(df_plot))
    ax.barh(posisi_y, nilai_shap, height=0.56, color=warna_batang, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=WARNA_SUMBU_NOL, linewidth=1.2, zorder=4)

    maks_abs = max(float(np.max(np.abs(nilai_shap))), 0.01)
    ruang_teks = maks_abs * 0.50
    ax.set_xlim(-(maks_abs + ruang_teks), maks_abs + ruang_teks)
    ax.margins(y=0.06)

    for y_idx, val in enumerate(nilai_shap):
        offset = maks_abs * 0.04
        if val >= 0:
            ax.text(
                val + offset, y_idx, f"{val:+.4f}",
                va="center", ha="left", fontsize=8.2, fontweight="bold", color=WARNA_PENDORONG,
            )
        else:
            ax.text(
                val - offset, y_idx, f"{val:+.4f}",
                va="center", ha="right", fontsize=8.2, fontweight="bold", color=WARNA_PROTEKTIF,
            )

    ax.set_yticks(posisi_y)
    ax.set_yticklabels(label_y, fontsize=8.4, color=WARNA_TEKS_UTAMA)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=7.8, colors=WARNA_TEKS_SEKUNDER)

    ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E4E4E7", zorder=0)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(WARNA_BORDER)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.set_xlabel(
        "Kontribusi SHAP (Kiri: Protektif / Teal | Kanan: Pendorong Risiko / Crimson)",
        fontsize=8.0,
        color=WARNA_TEKS_SEKUNDER,
        labelpad=8,
    )
    fig.tight_layout(pad=1.0)
    return fig


def buat_html_ringkasan_faktor_shap(
    pendorong: list[dict[str, Any]],
    protektif: list[dict[str, Any]],
    durasi_ms: float,
) -> str:
    """Merender ringkasan Top 3 faktor pendorong dan protektif beserta disclaimer."""
    def _baris_item(label: str, nilai: float, warna: str) -> str:
        return (
            '<div style="display:flex; justify-content:space-between; align-items:flex-start; '
            'gap:10px; padding:5px 0; border-bottom:1px solid #F4F4F5;">'
            f'<span style="font-size:12.5px; color:#09090B; line-height:1.4;">{html.escape(label)}</span>'
            f'<span class="num-val" style="font-size:12.5px; font-weight:600; color:{warna}; '
            f'white-space:nowrap;">{nilai:+.4f}</span>'
            "</div>"
        )

    blok_pendorong = (
        "".join(_baris_item(str(i["Label_Fitur"]), float(i["Nilai_SHAP"]), WARNA_PENDORONG) for i in pendorong[:3])
        if pendorong
        else '<div style="font-size:12px; color:#52525B;">Tidak ada faktor pendorong dominan.</div>'
    )
    blok_protektif = (
        "".join(_baris_item(str(i["Label_Fitur"]), float(i["Nilai_SHAP"]), WARNA_PROTEKTIF) for i in protektif[:3])
        if protektif
        else '<div style="font-size:12px; color:#52525B;">Tidak ada faktor protektif dominan.</div>'
    )

    return rapikan_html(
        f"""
        <div class="cs-card">
          <div style="margin-bottom:14px;">
            <div class="cs-card-title" style="font-size:13.5px; margin-bottom:6px;">
              Top 3 Pendorong Risiko
            </div>
            {blok_pendorong}
          </div>
          <div style="margin-bottom:14px;">
            <div class="cs-card-title" style="font-size:13.5px; margin-bottom:6px;">
              Top 3 Faktor Protektif
            </div>
            {blok_protektif}
          </div>
          <div style="padding:10px 12px; border-radius:8px; background:#F4F4F5;
                      border:1px solid #E4E4E7; display:flex; justify-content:space-between;
                      align-items:center; gap:10px; flex-wrap:wrap;">
            <div style="font-size:11.5px; color:#52525B; line-height:1.5; flex:1; min-width:200px;">
              <strong style="color:#09090B;">Disclaimer Medis:</strong> Alat bantu skrining awal
              berbasis CDC BRFSS 2022, bukan pengganti diagnosis dokter.
            </div>
            <span class="num-val" style="font-size:11px; color:#52525B; white-space:nowrap;">
              {durasi_ms:.1f} ms
            </span>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_kalibrasi(
    metrik_kalibrasi: list[dict[str, Any]],
    brier_mlp: float,
    brier_rf: float,
) -> str:
    """Merender ringkasan kalibrasi dan deteksi 4 sel CM pendamping Reliability Diagram."""
    baris_cm: list[str] = []
    for row in metrik_kalibrasi:
        sorot = bool(row.get("aktif", False))
        bg = "#FFF1F2" if sorot else "#FFFFFF"
        bobot = "600" if sorot else "400"
        sken = str(row["skenario"]).replace(" \u2014 ", " - ")
        baris_cm.append(
            f'<tr style="background:{bg};">'
            f'<td style="padding:7px 8px; font-size:12px; font-weight:{bobot}; color:#09090B; border-bottom:1px solid #F4F4F5;">{html.escape(sken)}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#09090B; border-bottom:1px solid #F4F4F5;">{int(row["tn"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#52525B; border-bottom:1px solid #F4F4F5;">{int(row["fp"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#52525B; border-bottom:1px solid #F4F4F5;">{int(row["fn"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; font-weight:600; color:#09090B; border-bottom:1px solid #F4F4F5;">{int(row["tp"]):,}</td>'
            "</tr>"
        )

    selisih_brier = brier_rf - brier_mlp
    baris_aktif = next(
        (r for r in metrik_kalibrasi if r.get("aktif")),
        {"tn": 39406, "fp": 7110, "fn": 642, "tp": 2045},
    )
    tn_akt, fp_akt = int(baris_aktif["tn"]), int(baris_aktif["fp"])
    fn_akt, tp_akt = int(baris_aktif["fn"]), int(baris_aktif["tp"])
    total_uji = max(tn_akt + fp_akt + fn_akt + tp_akt, 1)
    spec_pct = (tn_akt / max(tn_akt + fp_akt, 1)) * 100.0
    npv_pct = (tn_akt / max(tn_akt + fn_akt, 1)) * 100.0
    prev_pct = ((tp_akt + fn_akt) / total_uji) * 100.0

    return rapikan_html(
        f"""
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div>
            <div class="cs-card-title" style="font-size:14.5px;">
              Ringkasan Kalibrasi dan Deteksi Data Uji
            </div>
            <div class="cs-card-sub" style="margin-bottom:10px;">
              Rincian TN, FP, FN, dan TP pada 49,203 data uji
            </div>
            <div class="cs-table-wrap">
              <table style="width:100%; border-collapse:collapse;">
                <thead>
                  <tr style="font-size:11px; font-weight:600; color:#52525B; background:#F4F4F5;">
                    <th style="text-align:left; padding:7px 8px;">Titik Operasi</th>
                    <th style="text-align:right; padding:7px 8px;">TN</th>
                    <th style="text-align:right; padding:7px 8px;">FP</th>
                    <th style="text-align:right; padding:7px 8px;">FN</th>
                    <th style="text-align:right; padding:7px 8px;">TP</th>
                  </tr>
                </thead>
                <tbody>{"".join(baris_cm)}</tbody>
              </table>
            </div>
          </div>

          <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:8px;">
            <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px; padding:10px 11px;">
              <div style="font-size:11px; color:#52525B;">Specificity (t=0.37)</div>
              <div class="num-val" style="font-size:16px; font-weight:600; color:#09090B; margin-top:2px;">
                {spec_pct:.1f}%
              </div>
            </div>
            <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px; padding:10px 11px;">
              <div style="font-size:11px; color:#52525B;">NPV</div>
              <div class="num-val" style="font-size:16px; font-weight:600; color:#09090B; margin-top:2px;">
                {npv_pct:.1f}%
              </div>
            </div>
            <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px; padding:10px 11px;">
              <div style="font-size:11px; color:#52525B;">Prevalensi Uji</div>
              <div class="num-val" style="font-size:16px; font-weight:600; color:#09090B; margin-top:2px;">
                {prev_pct:.2f}%
              </div>
            </div>
          </div>

          <div style="background:#F4F4F5; border:1px solid #E4E4E7; border-radius:8px;
                      padding:11px 13px; font-size:12px; color:#52525B; line-height:1.55;">
            <strong style="color:#09090B; display:block; margin-bottom:3px;">
              Interpretasi Kalibrasi
            </strong>
            MLP Tuned mencatat Brier Score lebih rendah (<span class="num-val" style="color:#09090B; font-weight:600;">{brier_mlp:.4f}</span>)
            dibanding Random Forest (<span class="num-val" style="color:#09090B; font-weight:600;">{brier_rf:.4f}</span>, selisih {selisih_brier:.4f}).
            Focal Loss (<span class="num-val">alpha=0.75, gamma=2.0</span>) memusatkan skor kasus positif pada rentang
            <span class="num-val">0.37-0.60</span> tanpa SMOTE, sehingga ambang skrining
            <span class="num-val" style="color:#09090B; font-weight:600;">t = 0.37</span> mendeteksi
            <span class="num-val" style="color:#09090B; font-weight:600;">{tp_akt:,}</span> dari
            <span class="num-val" style="color:#09090B; font-weight:600;">{tp_akt + fn_akt:,}</span> kasus positif nyata.
          </div>
        </div>
        """
    )


def buat_html_shap_ranking_bars(
    df_shap: pd.DataFrame,
    warna_batang: str,
    jumlah: int = 10,
) -> str:
    """Merender daftar peringkat horizontal bar Mean |SHAP| terbaca utuh."""
    df_top = df_shap.head(jumlah).copy()
    if len(df_top) == 0:
        return rapikan_html(
            '<div style="font-size:12.5px; color:#52525B;">Data peringkat tidak tersedia.</div>'
        )
    nilai_maks = max(float(df_top["Mean_Abs_SHAP"].max()), 1e-6)
    baris_items: list[str] = []
    for idx, (_, row) in enumerate(df_top.iterrows(), start=1):
        fitur_raw = str(row["Fitur"])
        label = html.escape(format_nama_fitur_global(fitur_raw))
        val = float(row["Mean_Abs_SHAP"])
        lebar = min(100.0, (val / nilai_maks) * 100.0)
        baris_items.append(
            '<div style="display:grid; grid-template-columns:22px minmax(145px, 48%) 1fr 60px; '
            'align-items:center; gap:10px; font-size:12px; padding:5px 0; border-bottom:1px solid #F4F4F5;">'
            f'<span class="num-val" style="font-size:11.5px; color:#52525B;">{idx:02d}</span>'
            f'<span title="{html.escape(fitur_raw)}" style="color:#09090B; font-weight:500; '
            f'overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{label}</span>'
            '<div style="height:8px; background:#F4F4F5; border-radius:4px; overflow:hidden;">'
            f'<div style="height:100%; width:{lebar:.1f}%; background:{warna_batang}; border-radius:4px;"></div>'
            "</div>"
            f'<span class="num-val" style="text-align:right; color:#52525B; font-weight:500;">{val:.5f}</span>'
            "</div>"
        )
    return rapikan_html(f"<div>{''.join(baris_items)}</div>")


def buat_tabel_html_publikasi(
    df: pd.DataFrame,
    kolom_angka: list[str],
    indeks_sorotan: set[int] | None = None,
    format_desimal: dict[str, str] | None = None,
) -> str:
    """Merender tabel evaluasi bersih dengan sorotan aksen halus (#FFF1F2)."""
    sorotan = indeks_sorotan or set()
    fmt_map = format_desimal or {}

    header_sel = []
    for kol in df.columns:
        align = "right" if kol in kolom_angka else "left"
        header_sel.append(
            f'<th style="text-align:{align}; padding:10px 12px; font-size:11.5px; '
            "font-weight:600; color:#52525B; background:#F4F4F5; "
            'white-space:nowrap;">'
            f"{html.escape(str(kol))}</th>"
        )

    baris_html = []
    for idx_baris, (_, row) in enumerate(df.iterrows()):
        disorot = idx_baris in sorotan
        bg = "#FFF1F2" if disorot else "#FFFFFF"
        bobot = "600" if disorot else "400"
        sel_html = []
        for kol in df.columns:
            val = row[kol]
            if kol in kolom_angka:
                fmt = fmt_map.get(kol, "{:.4f}")
                teks = fmt.format(val) if pd.notna(val) else "-"
                sel_html.append(
                    f'<td class="num-val" style="text-align:right; padding:10px 12px; '
                    f"font-size:12.5px; font-weight:{bobot}; color:#09090B; "
                    f"border-bottom:1px solid #F4F4F5; background:{bg}; "
                    f'white-space:nowrap;">{teks}</td>'
                )
            else:
                teks_bersih = str(val).replace(" \u2014 ", " - ")
                sel_html.append(
                    f'<td style="text-align:left; padding:10px 12px; font-size:12.5px; '
                    f"font-weight:{bobot}; color:#09090B; border-bottom:1px solid #F4F4F5; "
                    f'background:{bg}; white-space:nowrap;">{html.escape(teks_bersih)}</td>'
                )
        baris_html.append(f"<tr>{''.join(sel_html)}</tr>")

    return rapikan_html(
        '<div class="cs-table-wrap">'
        '<table style="width:100%; border-collapse:collapse;">'
        f"<thead><tr>{''.join(header_sel)}</tr></thead>"
        f"<tbody>{''.join(baris_html)}</tbody>"
        "</table></div>"
    )
