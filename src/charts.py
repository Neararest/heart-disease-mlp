"""Komponen visualisasi klinis CardiovascularScreen: bersih, netral, simetris, & presisi."""

from __future__ import annotations

import html
import math
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WARNA_PRIMER = "#1A56F0"
WARNA_PROTEKTIF = "#1A56F0"
WARNA_PENDORONG = "#DC2626"
WARNA_SUMBU_NOL = "#CBD5E1"
WARNA_BORDER = "#E2E8F0"
WARNA_TEKS_UTAMA = "#0F172A"
WARNA_TEKS_SEKUNDER = "#475569"

_WARNA_TITIK_ZONA: dict[str, str] = {
    "rendah": "#059669",
    "sedang": "#D97706",
    "tinggi": "#DC2626",
}

_LABEL_RINGKAS_SHAP: dict[str, str] = {
    "Sex_Male": "Sex",
    "ChestScan_Yes": "Chest",
    "HadAngina_Yes": "Angina",
    "GeneralHealth_Excellent": "HealthEx",
    "GeneralHealth_Very good": "HealthVG",
    "GeneralHealth_Good": "HealthGd",
    "GeneralHealth_Fair": "HealthFr",
    "GeneralHealth_Poor": "HealthPr",
    "RemovedTeeth_None of them": "Teeth0",
    "RemovedTeeth_1 to 5": "Teeth1-5",
    "RemovedTeeth_6 or more, but not all": "Teeth6+",
    "RemovedTeeth_All": "TeethAll",
    "AgeCategory_Age 80 or older": "Age80+",
    "AgeCategory_Age 75 to 79": "Age75",
    "AgeCategory_Age 70 to 74": "Age70",
    "AgeCategory_Age 65 to 69": "Age65",
    "AgeCategory_Age 35 to 39": "Age35",
    "AgeCategory_Age 30 to 34": "Age30",
    "AgeCategory_Age 25 to 29": "Age25",
    "AgeCategory_Age 18 to 24": "Age18",
    "SmokerStatus_Never smoked": "Smoke0",
    "SmokerStatus_Former smoker": "SmokeFm",
    "HadStroke_Yes": "Stroke",
    "AlcoholDrinkers_Yes": "Alco",
    "PneumoVaxEver_Yes": "Pneumo",
    "DifficultyWalking_Yes": "Walk",
    "HadDiabetes_Yes": "DiabY",
    "HadDiabetes_No": "DiabN",
    "HadArthritis_Yes": "Arth",
    "HadCOPD_Yes": "COPD",
    "PhysicalHealthDays": "PhysDay",
}


def rapikan_html(teks: str) -> str:
    """Menghapus indentasi & baris kosong agar HTML tidak dirender sebagai blok kode."""
    return "\n".join(baris.strip() for baris in teks.splitlines() if baris.strip())


def potong_label_shap(teks: str, maks_karakter: int = 32) -> str:
    """Memotong label fitur+nilai yang terlalu panjang untuk sumbu Y grafik SHAP."""
    teks_bersih = " ".join(str(teks).split())
    if len(teks_bersih) <= maks_karakter:
        return teks_bersih
    return f"{teks_bersih[: maks_karakter - 1].rstrip()}…"


def singkatkan_label_fitur_shap(nama_fitur: str) -> str:
    """Membuat label pendek 6–9 karakter untuk sumbu X Pill-Bar Chart Top 12."""
    if nama_fitur in _LABEL_RINGKAS_SHAP:
        return _LABEL_RINGKAS_SHAP[nama_fitur]
    ringkas = (
        nama_fitur.replace("_Yes", "")
        .replace("_No", "0")
        .replace("AgeCategory_Age ", "Age")
        .replace("GeneralHealth_", "GH:")
        .replace("Difficulty", "Diff")
        .replace("Had", "")
    )
    return ringkas[:9]


def _badge_zona_netral(label: str, kode_zona: str) -> str:
    """Merender pill zona klinis netral dengan indikator titik 6px minimal."""
    warna_titik = _WARNA_TITIK_ZONA.get(kode_zona, "#64748B")
    return (
        '<span style="display:inline-flex; align-items:center; gap:6px; '
        "padding:4px 10px; border-radius:9999px; background:#F8FAFC; "
        "border:1px solid #E2E8F0; font-size:11.5px; font-weight:600; "
        'color:#0F172A; white-space:nowrap;">'
        f'<span style="width:6px; height:6px; border-radius:9999px; '
        f'background:{warna_titik}; flex-shrink:0;"></span>'
        f"<span>{html.escape(label)}</span>"
        "</span>"
    )


def buat_kartu_kpi_dashboard(
    nilai: str,
    label: str,
    bg_ikon: str,
    warna_ikon: str,
    svg_ikon: str,
    keterangan: str = "",
) -> str:
    """Merender kartu KPI responsif berikon lingkaran pastel (Dashboard & Evaluasi)."""
    blok_ket = ""
    if keterangan:
        blok_ket = (
            '<div style="font-size:11px; font-weight:400; color:#64748B; '
            f'margin-top:3px; line-height:1.35;">{html.escape(keterangan)}</div>'
        )
    return rapikan_html(
        f"""
        <div class="clinical-card" style="padding:16px 18px; min-height:86px; height:100%;
                    display:flex; align-items:center; gap:14px; margin-bottom:0;
                    box-sizing:border-box;">
          <div style="width:42px; height:42px; border-radius:9999px; background:{bg_ikon};
                      color:{warna_ikon}; display:flex; align-items:center;
                      justify-content:center; flex-shrink:0;">
            {svg_ikon}
          </div>
          <div style="min-width:0; flex:1;">
            <div class="num-val" style="font-size:clamp(18px, 1.45vw, 22px); font-weight:700;
                                        color:#0F172A; line-height:1.15;">
              {html.escape(nilai)}
            </div>
            <div style="font-size:12px; font-weight:500; color:#64748B; margin-top:3px;
                        line-height:1.3;">
              {html.escape(label)}
            </div>
            {blok_ket}
          </div>
        </div>
        """
    )


def buat_html_pill_bar_shap(
    df_shap_global: pd.DataFrame,
    jumlah_fitur: int = 12,
) -> str:
    """Merender Vertical Pill-Bar Chart Top 12 Mean |SHAP| skala linear jujur 2 tingkat."""
    df_top = df_shap_global.head(jumlah_fitur).copy()
    if len(df_top) == 0:
        return rapikan_html(
            '<div style="font-size:13px; color:#64748B;">Data SHAP belum tersedia.</div>'
        )

    nilai_maks = float(df_top["Mean_Abs_SHAP"].max())
    if nilai_maks <= 0.030:
        batas_y = 0.030
    elif nilai_maks <= 0.120:
        batas_y = 0.120
    else:
        batas_y = math.ceil(nilai_maks * 20.0) / 20.0

    ticks_y = [batas_y, batas_y * 2 / 3, batas_y / 3, 0.0]
    ticks_html = "".join(f"<span>{t:.3f}</span>" for t in ticks_y)

    kolom_bars: list[str] = []
    for _, row in df_top.iterrows():
        nama_penuh = str(row["Fitur"])
        nama_singkat = singkatkan_label_fitur_shap(nama_penuh)
        nilai = float(row["Mean_Abs_SHAP"])
        persen_utama = min(100.0, max(2.0, (nilai / batas_y) * 100.0))
        nama_penuh_esc = html.escape(nama_penuh)
        nama_singkat_esc = html.escape(nama_singkat)

        if nilai > 0.020:
            warna_fill = "#DC2626"
            warna_track = "#FEF2F2"
            kelas_bar = "pill-bar-fill pill-bar-dom"
            status_pengaruh = "Dominan"
        else:
            warna_fill = "#64748B"
            warna_track = "#F1F5F9"
            kelas_bar = "pill-bar-fill pill-bar-sup"
            status_pengaruh = "Pendukung"

        kolom_bars.append(
            '<div class="pill-col" style="position:relative; display:flex; '
            "flex-direction:column; align-items:center; justify-content:flex-start; "
            'min-width:0; cursor:pointer;">'
            '<div class="pill-tooltip">'
            f'<div style="font-weight:600;">{nama_penuh_esc}</div>'
            f'<div class="num-val" style="color:#CBD5E1;">SHAP: {nilai:.5f} &bull; {status_pengaruh}</div>'
            "</div>"
            '<div style="position:relative; width:clamp(10px, 1vw, 16px); height:216px; '
            f"border-radius:9999px; background:{warna_track}; overflow:hidden; "
            'display:flex; align-items:flex-end;">'
            f'<div class="{kelas_bar}" style="position:relative; width:100%; '
            f'border-radius:9999px; background:{warna_fill}; height:{persen_utama:.1f}%;"></div>'
            "</div>"
            f'<span title="{nama_penuh_esc}" style="margin-top:8px; height:16px; '
            "line-height:16px; font-size:11px; font-weight:500; color:#64748B; "
            "max-width:100%; overflow:hidden; text-overflow:ellipsis; "
            f'white-space:nowrap;">{nama_singkat_esc}</span>'
            "</div>"
        )

    return rapikan_html(
        f"""
        <div>
          <div style="display:flex; align-items:center; justify-content:flex-end; gap:14px;
                      margin:2px 0 -22px 0; font-size:11.5px; font-weight:500; color:#475569;">
            <span style="display:inline-flex; align-items:center; gap:6px;">
              <span style="width:9px; height:9px; border-radius:3px; background:#DC2626; display:inline-block;"></span>
              <span>Dominan (&gt; 0.020)</span>
            </span>
            <span style="display:inline-flex; align-items:center; gap:6px;">
              <span style="width:9px; height:9px; border-radius:3px; background:#64748B; display:inline-block;"></span>
              <span>Pendukung (&le; 0.020)</span>
            </span>
          </div>
          <div style="overflow-x:auto; overflow-y:visible; padding-bottom:2px;">
            <div style="width:100%; min-width:0; display:flex; align-items:flex-start;
                        gap:8px; padding-top:54px;">
              <div class="num-val" style="display:flex; flex-direction:column; justify-content:space-between;
                                          height:216px; line-height:1; font-size:11px; color:#64748B;
                                          padding-right:4px; text-align:right; width:42px; flex-shrink:0;">
                {ticks_html}
              </div>
              <div style="flex:1; min-width:0; display:grid;
                          grid-template-columns:repeat({len(df_top)}, minmax(0, 1fr));
                          gap:clamp(4px, 0.6vw, 8px); align-items:start;">
                {"".join(kolom_bars)}
              </div>
            </div>
          </div>
        </div>
        """
    )


def buat_html_donut_deteksi(
    skenario: dict[str, Any],
    judul: str = "Performa Skrining Medis (t = 0.37)",
) -> str:
    """Merender kartu Donut 2 segmen proporsional matematis (TP vs FN) + 4 sel CM."""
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

    judul_esc = html.escape(judul)
    tp_txt = f"{tp:,}"
    fn_txt = f"{fn:,}"
    tn_txt = f"{tn:,}"
    fp_txt = f"{fp:,}"

    svg_donut = (
        '<svg viewBox="0 0 180 180" width="100%" height="100%" '
        'style="transform:rotate(-90deg); display:block;">'
        '<circle cx="90" cy="90" r="66" fill="none" stroke="#F1F5F9" stroke-width="18"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="#1A56F0" stroke-width="18" stroke-dasharray="{p_tp:.2f} {keliling:.2f}" stroke-dashoffset="0"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="#DC2626" stroke-width="18" stroke-dasharray="{p_fn:.2f} {keliling:.2f}" stroke-dashoffset="{off_fn:.2f}"></circle>'
        "</svg>"
    )

    return rapikan_html(
        f"""
        <div class="clinical-card" style="padding:18px 20px; margin-bottom:0;">
          <div style="margin-bottom:8px;">
            <div class="card-title">{judul_esc}</div>
            <div class="card-sub">
              Proporsi Deteksi Kasus Positif Aktual ({total_pos:,} dari {total_uji:,} Uji)
            </div>
          </div>
          <div style="display:flex; align-items:center; justify-content:center;
                      gap:clamp(10px, 1.2vw, 18px); margin:10px 0 14px 0; flex-wrap:wrap;">
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:10px;
                        padding:7px 12px; text-align:center; flex-shrink:0;">
              <div class="num-val" style="font-size:14.5px; font-weight:700; color:#0F172A;">
                {rec_pct:.1f}%
              </div>
              <div style="font-size:10.5px; font-weight:500; color:#64748B;">Recall</div>
            </div>
            <div style="position:relative; width:clamp(128px, 11vw, 152px);
                        height:clamp(128px, 11vw, 152px); flex-shrink:0;">
              {svg_donut}
              <div style="position:absolute; inset:0; display:flex; flex-direction:column;
                          align-items:center; justify-content:center; pointer-events:none;">
                <span class="num-val" style="font-size:17px; font-weight:700; color:#0F172A;">
                  {tp_txt}
                </span>
                <span style="font-size:10.5px; font-weight:500; color:#64748B;">TP Terdeteksi</span>
              </div>
            </div>
          </div>
          <div style="padding-top:6px; font-size:12.5px;">
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:7px;">
              <span style="display:flex; align-items:center; gap:8px; color:#475569; font-weight:500;">
                <span style="width:10px; height:10px; border-radius:3px; background:#1A56F0; display:inline-block;"></span>
                Recall / TP Terdeteksi
              </span>
              <span class="num-val" style="font-weight:600; color:#0F172A;">{rec_pct:.1f}% ({tp_txt})</span>
            </div>
            <div style="display:flex; align-items:center; justify-content:space-between;">
              <span style="display:flex; align-items:center; gap:8px; color:#475569; font-weight:500;">
                <span style="width:10px; height:10px; border-radius:3px; background:#DC2626; display:inline-block;"></span>
                Terlewat / False Negative
              </span>
              <span class="num-val" style="font-weight:600; color:#DC2626;">{fn_pct:.1f}% ({fn_txt} kasus)</span>
            </div>
            <div style="border-top:1px dashed #E2E8F0; margin-top:9px; padding-top:8px;">
              <div style="font-size:10.5px; font-weight:600; text-transform:uppercase;
                          letter-spacing:0.04em; color:#64748B; margin-bottom:6px;">
                Kelas Negatif Aktual ({total_neg:,})
              </div>
              <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:7px;">
                <span style="display:flex; align-items:center; gap:8px; color:#475569; font-weight:500;">
                  <span style="width:10px; height:10px; border-radius:3px; background:#10B981; display:inline-block;"></span>
                  Specificity / TN Sehat
                </span>
                <span class="num-val" style="font-weight:600; color:#0F172A;">{spec_pct:.1f}% ({tn_txt})</span>
              </div>
              <div style="display:flex; align-items:center; justify-content:space-between;">
                <span style="display:flex; align-items:center; gap:8px; color:#475569; font-weight:500;">
                  <span style="width:10px; height:10px; border-radius:3px; background:#D97706; display:inline-block;"></span>
                  False Positive (Alarm Skrining)
                </span>
                <span class="num-val" style="font-weight:600; color:#475569;">{fpr_pct:.1f}% ({fp_txt} kasus)</span>
              </div>
            </div>
          </div>
        </div>
        """
    )


def buat_html_riwayat_skrining(riwayat: list[dict[str, Any]]) -> str:
    """Merender kartu Rincian & Riwayat Hasil Skrining Pasien netral tanpa strip warna."""
    ikon_kosong = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#64748B" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round">'
        '<path d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2"></path>'
        '<rect x="9" y="3" width="6" height="4" rx="1"></rect>'
        '<path d="M9 14l2 2 4-4"></path></svg>'
    )

    if not riwayat:
        return rapikan_html(
            f"""
            <div class="clinical-card dash-stretch-card" style="padding:18px 20px; margin-bottom:0;
                        display:flex; flex-direction:column; flex:1 1 auto; height:100%;">
              <div class="card-header-clean" style="margin-bottom:14px;">
                <div>
                  <div class="card-title">Rincian &amp; Riwayat Hasil Skrining Pasien</div>
                  <div class="card-sub">
                    Rekam otomatis seluruh hasil analisis pasien pada sesi browser aktif
                  </div>
                </div>
                <span class="pill-meta">0 Pasien</span>
              </div>
              <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;
                          padding:26px 20px; min-height:210px; text-align:center; flex:1 1 auto;
                          display:flex; flex-direction:column; align-items:center;
                          justify-content:center;">
                <div style="width:40px; height:40px; border-radius:10px; background:#FFFFFF;
                            border:1px solid #E2E8F0; display:inline-flex; align-items:center;
                            justify-content:center; margin-bottom:10px;">
                  {ikon_kosong}
                </div>
                <div class="card-title" style="font-size:14px; margin-bottom:4px;">
                  Belum Ada Data Skrining pada Sesi Ini
                </div>
                <div style="font-size:12.5px; color:#64748B; max-width:440px; margin:0 auto;
                            line-height:1.55;">
                  Buka menu <strong>Skrining Pasien</strong>, lengkapi formulir profil kesehatan,
                  lalu klik <strong>Analisis Risiko Sekarang</strong>. Ringkasan skor risiko dan
                  faktor dominan pasien akan tercatat otomatis di sini.
                </div>
              </div>
            </div>
            """
        )

    terakhir = riwayat[0]
    badge_terakhir = _badge_zona_netral(
        str(terakhir["zona_label"]), str(terakhir["zona_kode"])
    )

    # Tampilkan 2 faktor SHAP utama berdampingan dalam grid 2 kolom agar sub-kartu ringkas
    baris_faktor_utama: list[str] = []
    for label_f, val_f in terakhir.get("faktor_utama_2", []):
        arah_txt = "Pendorong risiko" if val_f >= 0 else "Faktor protektif"
        titik_f = "#DC2626" if val_f >= 0 else "#1A56F0"
        baris_faktor_utama.append(
            '<div style="display:flex; justify-content:space-between; align-items:flex-start; '
            "gap:10px; padding:7px 10px; border-radius:8px; background:#FFFFFF; "
            'border:1px solid #E2E8F0; min-width:0;">'
            '<span style="display:flex; align-items:flex-start; gap:7px; min-width:0; flex:1; '
            'font-size:12px; color:#0F172A; line-height:1.4; overflow-wrap:anywhere;">'
            f'<span style="width:6px; height:6px; border-radius:9999px; background:{titik_f}; '
            'flex-shrink:0; margin-top:5px;"></span>'
            f'<span>{html.escape(str(label_f))} <span style="color:#64748B;">({arah_txt})</span></span>'
            "</span>"
            f'<span class="num-val" style="flex-shrink:0; white-space:nowrap; font-size:12px; '
            f'font-weight:600; color:#0F172A;">{val_f:+.4f}</span>'
            "</div>"
        )
    blok_faktor = (
        f'<div class="riwayat-faktor-grid">{"".join(baris_faktor_utama)}</div>'
        if baris_faktor_utama
        else ""
    )

    baris_tabel: list[str] = []
    for item in riwayat:
        badge_row = _badge_zona_netral(str(item["zona_label"]), str(item["zona_kode"]))
        baris_tabel.append(
            "<tr>"
            f'<td class="num-val" style="padding:9px 10px; font-size:12px; color:#64748B; border-bottom:1px solid #F1F5F9;">{item["nomor"]}</td>'
            f'<td class="num-val" style="padding:9px 10px; font-size:12px; color:#475569; border-bottom:1px solid #F1F5F9; white-space:nowrap;">{html.escape(item["waktu"])}</td>'
            f'<td style="padding:9px 10px; font-size:12px; color:#0F172A; font-weight:500; border-bottom:1px solid #F1F5F9;">{html.escape(item["profil_ringkas"])}</td>'
            f'<td class="num-val" style="padding:9px 10px; font-size:12px; font-weight:600; color:#0F172A; text-align:right; border-bottom:1px solid #F1F5F9; white-space:nowrap;">{item["skor_risiko"]:.4f}</td>'
            f'<td style="padding:9px 10px; text-align:center; border-bottom:1px solid #F1F5F9;">{badge_row}</td>'
            f'<td style="padding:9px 10px; font-size:12px; color:#475569; border-bottom:1px solid #F1F5F9; overflow-wrap:anywhere;">{html.escape(str(item["pendorong_utama"]))}</td>'
            "</tr>"
        )

    return rapikan_html(
        f"""
        <div class="clinical-card dash-stretch-card" style="padding:18px 20px; margin-bottom:0;
                    display:flex; flex-direction:column; flex:1 1 auto; height:100%;">
          <div class="card-header-clean" style="margin-bottom:12px; flex-shrink:0;">
            <div>
              <div class="card-title">Rincian dan Riwayat Hasil Skrining Pasien</div>
              <div class="card-sub">
                Ringkasan pasien dan catatan skrining per sesi
              </div>
            </div>
            <span class="pill-meta">{len(riwayat)} Pasien</span>
          </div>

          <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;
                      padding:13px 15px; margin-bottom:14px; flex-shrink:0;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start;
                        gap:12px; flex-wrap:wrap;">
              <div>
                <div class="num-val" style="font-size:11px; font-weight:600; color:#64748B;
                                            text-transform:uppercase; letter-spacing:0.04em;">
                  Pasien Terakhir &middot; Urutan {terakhir["nomor"]} ({html.escape(terakhir["waktu"])})
                </div>
                <div style="font-size:13.5px; font-weight:600; color:#0F172A; margin-top:4px;">
                  {html.escape(terakhir["profil_ringkas"])}
                </div>
              </div>
              <div style="display:flex; align-items:center; gap:10px;">
                <span class="num-val" style="font-size:18px; font-weight:600; color:#0F172A;">
                  {terakhir["skor_risiko"]:.4f}
                </span>
                {badge_terakhir}
              </div>
            </div>
            <div style="font-size:12.5px; color:#475569; margin-top:7px; line-height:1.5;">
              {html.escape(terakhir["rekomendasi"])}
            </div>
            {blok_faktor}
          </div>

          <div class="riwayat-table-shell">
            <div class="riwayat-table-scroll">
              <table class="riwayat-table" style="width:100%; border-collapse:collapse; min-width:520px;">
                <thead>
                  <tr style="font-size:11.5px; font-weight:600; color:#64748B;">
                    <th style="text-align:left; padding:9px 10px;">No</th>
                    <th style="text-align:left; padding:9px 10px;">Jam</th>
                    <th style="text-align:left; padding:9px 10px;">Profil Pasien</th>
                    <th style="text-align:right; padding:9px 10px;">Skor Risiko</th>
                    <th style="text-align:center; padding:9px 10px;">Zona</th>
                    <th style="text-align:left; padding:9px 10px;">Pendorong Utama</th>
                  </tr>
                </thead>
                <tbody>
                  {"".join(baris_tabel)}
                </tbody>
              </table>
            </div>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_sesi(riwayat: list[dict[str, Any]]) -> str:
    """Merender kartu Ringkasan Sesi Skrining dengan warna semantik zona."""
    total = len(riwayat)
    jml_rendah = sum(1 for r in riwayat if r["zona_kode"] == "rendah")
    jml_sedang = sum(1 for r in riwayat if r["zona_kode"] == "sedang")
    jml_tinggi = sum(1 for r in riwayat if r["zona_kode"] == "tinggi")

    if riwayat:
        skor_akhir_txt = f"{riwayat[0]['skor_risiko']:.4f}"
        warna_skor_akhir = _WARNA_TITIK_ZONA.get(
            str(riwayat[0]["zona_kode"]), "#0F172A"
        )
        sub_skor_akhir = html.escape(riwayat[0]["zona_label"])
    else:
        skor_akhir_txt = "-"
        warna_skor_akhir = "#64748B"
        sub_skor_akhir = "Belum ada analisis"

    return rapikan_html(
        f"""
        <div class="clinical-card dash-stretch-card" style="padding:18px 20px; margin-bottom:0;
                    display:flex; flex-direction:column; justify-content:space-between;
                    gap:12px; flex:1 1 auto; height:100%;">
          <div class="card-header-clean" style="margin-bottom:0;">
            <div class="card-title">Ringkasan Sesi Skrining</div>
            <span class="pill-meta">Sesi Aktif</span>
          </div>

          <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px 14px;">
              <div style="font-size:11.5px; font-weight:500; color:#64748B;">Total Diskrining</div>
              <div class="num-val" style="font-size:22px; font-weight:700; color:#0F172A; margin-top:4px;">
                {total}
              </div>
              <div style="font-size:11px; color:#64748B; margin-top:2px;">pasien sesi ini</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:12px 14px;">
              <div style="font-size:11.5px; font-weight:500; color:#64748B;">Skor Terakhir</div>
              <div class="num-val" style="font-size:22px; font-weight:700; color:{warna_skor_akhir}; margin-top:4px;">
                {skor_akhir_txt}
              </div>
              <div style="font-size:11px; color:#64748B; margin-top:2px;">{sub_skor_akhir}</div>
            </div>
          </div>

          <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; text-align:center;">
            <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:10px;
                        padding:10px 8px; color:#059669;">
              <div class="num-val" style="font-size:18px; font-weight:700; color:#059669;">{jml_rendah}</div>
              <div style="font-size:11.5px; font-weight:600; color:#059669; margin-top:2px;">Rendah</div>
            </div>
            <div style="background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px;
                        padding:10px 8px; color:#D97706;">
              <div class="num-val" style="font-size:18px; font-weight:700; color:#D97706;">{jml_sedang}</div>
              <div style="font-size:11.5px; font-weight:600; color:#D97706; margin-top:2px;">Sedang</div>
            </div>
            <div style="background:#FEF2F2; border:1px solid #FECACA; border-radius:10px;
                        padding:10px 8px; color:#DC2626;">
              <div class="num-val" style="font-size:18px; font-weight:700; color:#DC2626;">{jml_tinggi}</div>
              <div style="font-size:11.5px; font-weight:600; color:#DC2626; margin-top:2px;">Tinggi</div>
            </div>
          </div>

          <div style="font-size:11.5px; color:#64748B; line-height:1.45;">
            Riwayat tersimpan sementara pada sesi lokal browser dan tidak dikirim ke server eksternal.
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
    """Merender Kartu Skor Risiko klinis bersih (Chip + Ring SVG + Threshold Track)."""
    thr_sedang = float(zona["threshold_sedang"])
    thr_tinggi = float(zona["threshold_tinggi"])

    persen_rendah = (thr_sedang / batas_skala_maks) * 100.0
    persen_sedang = ((thr_tinggi - thr_sedang) / batas_skala_maks) * 100.0
    persen_tinggi = max(0.0, 100.0 - persen_rendah - persen_sedang)

    posisi_skor = min(max(skor_risiko / batas_skala_maks, 0.01), 0.99) * 100.0
    posisi_thr_sedang = persen_rendah
    posisi_thr_tinggi = persen_rendah + persen_sedang

    keliling_ring = 251.3
    offset_ring = keliling_ring * (1.0 - min(1.0, max(0.0, skor_risiko)))

    kode_zona = str(zona.get("kode", "rendah"))
    warna_ring = _WARNA_TITIK_ZONA.get(kode_zona, WARNA_PRIMER)
    badge_zona = _badge_zona_netral(str(zona["label"]), kode_zona)
    rekomendasi = html.escape(str(zona["rekomendasi"]))

    blok_chip = ""
    if profil_chip:
        blok_chip = (
            '<div style="display:inline-flex; align-items:center; gap:6px; '
            "padding:5px 11px; border-radius:8px; background:#F8FAFC; "
            "border:1px solid #E2E8F0; font-size:12px; font-weight:500; "
            'color:#475569; margin-bottom:14px;">'
            f"<span>{html.escape(profil_chip)}</span>"
            "</div>"
        )

    svg_ring = (
        '<svg viewBox="0 0 100 100" width="88" height="88" style="transform:rotate(-90deg);">'
        '<circle cx="50" cy="50" r="40" fill="none" stroke="#F1F5F9" stroke-width="9"></circle>'
        f'<circle cx="50" cy="50" r="40" fill="none" stroke="{warna_ring}" stroke-width="9" stroke-linecap="round" stroke-dasharray="{keliling_ring:.1f}" stroke-dashoffset="{offset_ring:.1f}"></circle>'
        "</svg>"
    )

    return rapikan_html(
        f"""
        <div class="clinical-card" style="padding:18px 20px;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:10px;">
            <span style="font-size:11.5px; font-weight:600; text-transform:uppercase;
                         letter-spacing:0.04em; color:#64748B;">
              INDEKS RISIKO PENYAKIT JANTUNG
            </span>
            {badge_zona}
          </div>

          {blok_chip}

          <div style="display:flex; align-items:center; gap:18px; margin-bottom:18px;">
            <div style="position:relative; width:88px; height:88px; flex-shrink:0;">
              {svg_ring}
              <div style="position:absolute; inset:0; display:flex; flex-direction:column;
                          align-items:center; justify-content:center; line-height:1.1;">
                <span class="num-val" style="font-size:15px; font-weight:700; color:#0F172A;">
                  {skor_risiko:.2f}
                </span>
                <span style="font-size:10px; font-weight:500; color:#64748B; margin-top:2px;">
                  Indeks
                </span>
              </div>
            </div>
            <div>
              <div class="num-val" style="font-size:32px; font-weight:600; line-height:1.08; color:#0F172A;">
                {skor_risiko:.4f}
              </div>
              <div style="font-size:12px; color:#64748B; margin-top:5px;">
                Ambang OOF Terkunci:
                <span class="num-val" style="font-weight:600; color:#0F172A;">
                  {thr_sedang:.2f} / {thr_tinggi:.2f}
                </span>
              </div>
              <div style="font-size:11px; color:#64748B; margin-top:3px; line-height:1.35;">
                Skor indeks relatif Focal Loss (bukan probabilitas absolut).
              </div>
            </div>
          </div>

          <div style="margin:12px 0 6px 0;">
            <div style="position:relative; height:10px; width:100%; border-radius:9999px;
                        overflow:visible; display:flex; background:#F1F5F9; border:1px solid #E2E8F0;">
              <div style="width:{persen_rendah:.2f}%; background:#ECFDF5; border-right:1.5px solid #10B981;
                          height:100%; border-radius:9999px 0 0 9999px;"></div>
              <div style="width:{persen_sedang:.2f}%; background:#FFFBEB; border-right:1.5px solid #F59E0B;
                          height:100%;"></div>
              <div style="width:{persen_tinggi:.2f}%; background:#FEF2F2; height:100%;
                          border-radius:0 9999px 9999px 0;"></div>
              <div style="position:absolute; left:calc({posisi_skor:.2f}% - 5px); top:-5px;
                          width:10px; height:18px; background:#0F172A; border-radius:3px;
                          border:2px solid #FFFFFF; box-shadow:0 2px 5px rgba(15,23,42,0.24);"
                   title="Skor Pasien: {skor_risiko:.4f}"></div>
            </div>
            <div class="num-val" style="position:relative; height:20px; margin-top:6px; font-size:11px;">
              <span style="position:absolute; left:0; color:#64748B;">0.00</span>
              <span style="position:absolute; left:{posisi_thr_sedang:.2f}%; transform:translateX(-50%);
                           color:#475569; font-weight:600;">{thr_sedang:.2f}</span>
              <span style="position:absolute; left:{posisi_thr_tinggi:.2f}%; transform:translateX(-50%);
                           color:#0F172A; font-weight:600;">{thr_tinggi:.2f}</span>
              <span style="position:absolute; right:0; color:#64748B;">{batas_skala_maks:.2f}+</span>
            </div>
          </div>

          <div style="margin-top:12px; padding:12px 14px; border-radius:10px; background:#F8FAFC;
                      border:1px solid #E2E8F0; font-size:12.5px; line-height:1.55; color:#475569;">
            <strong style="color:#0F172A; display:block; margin-bottom:4px;">Rekomendasi Klinis</strong>
            {rekomendasi}
          </div>
        </div>
        """
    )


buat_html_threshold_track = buat_html_kartu_skor_risiko


def buat_grafik_shap_lokal(df_shap_top: pd.DataFrame) -> plt.Figure:
    """Membuat Diverging Horizontal Bar Chart SHAP lokal bebas tabrakan teks."""
    df_plot = df_shap_top.iloc[::-1].copy()

    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=160, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    nilai_shap = df_plot["Nilai_SHAP"].to_numpy(dtype=float)
    label_y = [potong_label_shap(str(lbl), 36) for lbl in df_plot["Label_Fitur"]]
    warna_batang = [
        WARNA_PENDORONG if val >= 0 else WARNA_PROTEKTIF for val in nilai_shap
    ]

    posisi_y = np.arange(len(df_plot))
    ax.barh(
        posisi_y,
        nilai_shap,
        height=0.56,
        color=warna_batang,
        edgecolor="none",
        zorder=3,
    )
    ax.axvline(0.0, color=WARNA_SUMBU_NOL, linewidth=1.2, zorder=4)

    maks_abs = max(float(np.max(np.abs(nilai_shap))), 0.01)
    ruang_teks = maks_abs * 0.50
    ax.set_xlim(-(maks_abs + ruang_teks), maks_abs + ruang_teks)
    ax.margins(y=0.06)

    for y_idx, val in enumerate(nilai_shap):
        offset = maks_abs * 0.04
        if val >= 0:
            ax.text(
                val + offset,
                y_idx,
                f"{val:+.4f}",
                va="center",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                color=WARNA_PENDORONG,
            )
        else:
            ax.text(
                val - offset,
                y_idx,
                f"{val:+.4f}",
                va="center",
                ha="right",
                fontsize=8.2,
                fontweight="bold",
                color=WARNA_PROTEKTIF,
            )

    ax.set_yticks(posisi_y)
    ax.set_yticklabels(label_y, fontsize=8.4, color=WARNA_TEKS_UTAMA)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=7.8, colors=WARNA_TEKS_SEKUNDER)

    ax.grid(axis="x", linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(WARNA_BORDER)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.set_xlabel(
        "Kontribusi SHAP  |  Kiri: Protektif (Biru)  •  Kanan: Pendorong Risiko (Merah)",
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
    """Merender kartu stacked vertikal Top 3 Pendorong & Protektif tanpa garis pemisah."""

    def _baris_item(label: str, nilai: float, warna_dot: str) -> str:
        return (
            '<div style="display:flex; justify-content:space-between; '
            'align-items:flex-start; gap:12px; margin-bottom:7px;">'
            '<span style="display:flex; align-items:flex-start; gap:6px; '
            "min-width:0; flex:1; font-size:12.5px; color:#475569; "
            'line-height:1.4; overflow-wrap:anywhere;">'
            f'<span style="width:6px; height:6px; border-radius:50%; '
            f'background:{warna_dot}; flex-shrink:0; margin-top:6px;"></span>'
            f"<span>{html.escape(label)}</span>"
            "</span>"
            '<span class="num-val" style="flex-shrink:0; white-space:nowrap; '
            'font-size:12.5px; font-weight:600; color:#0F172A;">'
            f"{nilai:+.4f}</span>"
            "</div>"
        )

    if pendorong:
        blok_pendorong = "".join(
            _baris_item(str(item["Label_Fitur"]), float(item["Nilai_SHAP"]), "#DC2626")
            for item in pendorong[:3]
        )
    else:
        blok_pendorong = (
            '<div style="font-size:12px; color:#64748B; margin-bottom:4px;">'
            "Tidak ada faktor pendorong risiko dominan pada profil ini.</div>"
        )

    if protektif:
        blok_protektif = "".join(
            _baris_item(str(item["Label_Fitur"]), float(item["Nilai_SHAP"]), "#1A56F0")
            for item in protektif[:3]
        )
    else:
        blok_protektif = (
            '<div style="font-size:12px; color:#64748B; margin-bottom:4px;">'
            "Tidak ada faktor protektif dominan pada profil ini.</div>"
        )

    return rapikan_html(
        f"""
        <div class="clinical-card" style="padding:16px 18px;">
          <div>
            <div style="margin-bottom:14px;">
              <div class="card-title" style="font-size:13.5px; margin-bottom:9px;">
                Top 3 Pendorong Risiko
              </div>
              {blok_pendorong}
            </div>
            <div style="margin-bottom:14px;">
              <div class="card-title" style="font-size:13.5px; margin-bottom:9px;">
                Top 3 Faktor Protektif Utama
              </div>
              {blok_protektif}
            </div>
          </div>
          <div style="padding:10px 12px; border-radius:8px; background:#F8FAFC;
                      border:1px solid #E2E8F0; display:flex; justify-content:space-between;
                      align-items:center; gap:12px;">
            <div style="font-size:11.5px; color:#64748B; line-height:1.5;">
              <strong style="color:#0F172A;">Disclaimer Medis:</strong> Skor dihasilkan oleh model
              pembelajaran mesin berbasis CDC BRFSS 2022 untuk skrining awal dan edukasi,
              <strong style="color:#0F172A;">bukan pengganti diagnosis dokter</strong>.
            </div>
            <span class="num-val" style="padding:2px 8px; border-radius:999px; background:#FFFFFF;
                                         border:1px solid #E2E8F0; font-size:11px; color:#475569;
                                         white-space:nowrap; flex-shrink:0;">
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
    """Merender kartu Ringkasan Kalibrasi & Deteksi Data Uji pendamping Reliability Diagram."""
    baris_cm: list[str] = []
    for row in metrik_kalibrasi:
        sorot = bool(row.get("aktif", False))
        bg = "#F1F5FF" if sorot else "#FFFFFF"
        bobot = "600" if sorot else "400"
        baris_cm.append(
            f'<tr style="background:{bg};">'
            f'<td style="padding:7px 8px; font-size:12px; font-weight:{bobot}; color:#0F172A; border-bottom:1px solid #F1F5F9;">{html.escape(str(row["skenario"]))}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#0F172A; border-bottom:1px solid #F1F5F9;">{int(row["tn"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#475569; border-bottom:1px solid #F1F5F9;">{int(row["fp"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; color:#475569; border-bottom:1px solid #F1F5F9;">{int(row["fn"]):,}</td>'
            f'<td class="num-val" style="padding:7px 8px; font-size:12px; text-align:right; font-weight:600; color:#0F172A; border-bottom:1px solid #F1F5F9;">{int(row["tp"]):,}</td>'
            "</tr>"
        )

    selisih_brier = brier_rf - brier_mlp
    baris_aktif = next(
        (r for r in metrik_kalibrasi if r.get("aktif")),
        metrik_kalibrasi[0]
        if metrik_kalibrasi
        else {"tn": 39406, "fp": 7110, "fn": 642, "tp": 2045},
    )
    tn_akt = int(baris_aktif["tn"])
    fp_akt = int(baris_aktif["fp"])
    fn_akt = int(baris_aktif["fn"])
    tp_akt = int(baris_aktif["tp"])
    total_uji = max(tn_akt + fp_akt + fn_akt + tp_akt, 1)
    spec_pct = (tn_akt / max(tn_akt + fp_akt, 1)) * 100.0
    npv_pct = (tn_akt / max(tn_akt + fn_akt, 1)) * 100.0
    prev_pct = ((tp_akt + fn_akt) / total_uji) * 100.0

    return rapikan_html(
        f"""
        <div class="kalibrasi-stretch" style="display:flex; flex-direction:column;
                    justify-content:space-between; gap:10px; flex:1 1 auto; height:100%;">
          <div>
            <div class="card-title" style="font-size:14.5px; margin-bottom:3px;">
              Ringkasan Kalibrasi dan Deteksi Data Uji
            </div>
            <div class="card-sub" style="margin-bottom:10px;">
              Rincian TN, FP, FN, dan TP
            </div>

            <div style="overflow-x:auto; border:1px solid #E2E8F0; border-radius:10px;">
              <table style="width:100%; border-collapse:collapse;">
                <thead>
                  <tr style="font-size:11px; font-weight:600; color:#64748B; background:#F8FAFC;">
                    <th style="text-align:left; padding:7px 8px;">Titik Operasi</th>
                    <th style="text-align:right; padding:7px 8px;">TN</th>
                    <th style="text-align:right; padding:7px 8px;">FP</th>
                    <th style="text-align:right; padding:7px 8px;">FN</th>
                    <th style="text-align:right; padding:7px 8px;">TP</th>
                  </tr>
                </thead>
                <tbody>
                  {"".join(baris_cm)}
                </tbody>
              </table>
            </div>
          </div>

          <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:9px 11px;">
              <div style="font-size:10.5px; font-weight:600; color:#64748B;">BRIER MLP TUNED</div>
              <div class="num-val" style="font-size:18.5px; font-weight:600; color:#0F172A; margin-top:2px;">
                {brier_mlp:.4f}
              </div>
              <div style="font-size:10.5px; color:#64748B;">Lebih rendah lebih baik</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:9px 11px;">
              <div style="font-size:10.5px; font-weight:600; color:#64748B;">BRIER RANDOM FOREST</div>
              <div class="num-val" style="font-size:18.5px; font-weight:600; color:#0F172A; margin-top:2px;">
                {brier_rf:.4f}
              </div>
              <div style="font-size:10.5px; color:#64748B;">Selisih -{selisih_brier:.4f} lebih akurat</div>
            </div>
          </div>

          <div style="display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:8px;">
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:9px 11px;">
              <div style="font-size:10.5px; font-weight:600; color:#64748B;">Specificity (t=0.37)</div>
              <div class="num-val" style="font-size:16px; font-weight:700; color:#0F172A; margin-top:2px;">
                {spec_pct:.1f}%
              </div>
              <div style="font-size:10.5px; color:#64748B;">Kasus sehat tepat</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:9px 11px;">
              <div style="font-size:10.5px; font-weight:600; color:#64748B;">NPV (Negatif Akurat)</div>
              <div class="num-val" style="font-size:16px; font-weight:700; color:#0F172A; margin-top:2px;">
                {npv_pct:.1f}%
              </div>
              <div style="font-size:10.5px; color:#64748B;">TN / (TN + FN)</div>
            </div>
            <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:9px 11px;">
              <div style="font-size:10.5px; font-weight:600; color:#64748B;">Prevalensi Uji</div>
              <div class="num-val" style="font-size:16px; font-weight:700; color:#0F172A; margin-top:2px;">
                {prev_pct:.2f}%
              </div>
              <div style="font-size:10.5px; color:#64748B;">Kelas positif asli</div>
            </div>
          </div>

          <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;
                      padding:10px 12px; font-size:12px; color:#475569; line-height:1.5;">
            <strong style="color:#0F172A; display:block; margin-bottom:3px;">
              Interpretasi Kalibrasi
            </strong>
            MLP Tuned mencatat Brier Score lebih rendah (<span class="num-val" style="color:#0F172A; font-weight:600;">{brier_mlp:.4f}</span>)
            dengan deviasi kalibrasi lebih kecil dibanding Random Forest (<span class="num-val" style="color:#0F172A; font-weight:600;">{brier_rf:.4f}</span>),
            meski keluarannya belum terkalibrasi secara probabilitas absolut tanpa kalibrasi <em>post-hoc</em> (Platt/Isotonic).
            Penggunaan Focal Loss (<span class="num-val">alpha=0.75, gamma=2.0</span>) memusatkan skor indeks risiko
            kasus positif di rentang <span class="num-val">0.37–0.60</span> tanpa SMOTE,
            sehingga ambang skrining <span class="num-val" style="color:#0F172A; font-weight:600;">t = 0.37</span>
            menjaring <span class="num-val" style="color:#0F172A; font-weight:600;">{tp_akt:,}</span> dari
            <span class="num-val" style="color:#0F172A; font-weight:600;">{tp_akt + fn_akt:,}</span> kasus positif nyata.
          </div>
        </div>
        """
    )


def buat_html_shap_ranking_bars(
    df_shap: pd.DataFrame,
    warna_batang: str,
    jumlah: int = 10,
) -> str:
    """Merender daftar peringkat horizontal bar Mean |SHAP| untuk halaman Analisis SHAP."""
    df_top = df_shap.head(jumlah).copy()
    if len(df_top) == 0:
        return rapikan_html(
            '<div style="font-size:12.5px; color:#64748B;">Data peringkat tidak tersedia.</div>'
        )
    nilai_maks = max(float(df_top["Mean_Abs_SHAP"].max()), 1e-6)
    baris_items: list[str] = []
    for idx, (_, row) in enumerate(df_top.iterrows(), start=1):
        fitur = html.escape(str(row["Fitur"]))
        val = float(row["Mean_Abs_SHAP"])
        lebar = min(100.0, (val / nilai_maks) * 100.0)
        baris_items.append(
            '<div style="display:grid; grid-template-columns:22px minmax(120px, 38%) 1fr 58px; '
            'align-items:center; gap:10px; font-size:12px; margin-bottom:10px;">'
            f'<span class="num-val" style="font-size:11.5px; color:#64748B;">{idx:02d}</span>'
            f'<span title="{fitur}" style="color:#0F172A; font-weight:500; '
            f'overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{fitur}</span>'
            '<div style="height:9px; background:#F1F5F9; border-radius:9999px; overflow:hidden;">'
            f'<div style="height:100%; width:{lebar:.1f}%; background:{warna_batang}; border-radius:9999px;"></div>'
            "</div>"
            f'<span class="num-val" style="text-align:right; color:#475569; font-weight:500;">{val:.5f}</span>'
            "</div>"
        )
    return rapikan_html(f"<div>{''.join(baris_items)}</div>")


def buat_tabel_html_publikasi(
    df: pd.DataFrame,
    kolom_angka: list[str],
    indeks_sorotan: set[int] | None = None,
    format_desimal: dict[str, str] | None = None,
) -> str:
    """Merender tabel evaluasi bersih tanpa strip pinggir tebal (sorotan #F1F5FF halus)."""
    sorotan = indeks_sorotan or set()
    fmt_map = format_desimal or {}

    header_sel = []
    for kol in df.columns:
        align = "right" if kol in kolom_angka else "left"
        header_sel.append(
            f'<th style="text-align:{align}; padding:10px 12px; font-size:11.5px; '
            "font-weight:600; color:#64748B; background:#F8FAFC; "
            'white-space:nowrap;">'
            f"{html.escape(str(kol))}</th>"
        )

    baris_html = []
    for idx_baris, (_, row) in enumerate(df.iterrows()):
        disorot = idx_baris in sorotan
        bg = "#F1F5FF" if disorot else "#FFFFFF"
        bobot = "600" if disorot else "400"
        sel_html = []
        for kol in df.columns:
            val = row[kol]
            if kol in kolom_angka:
                fmt = fmt_map.get(kol, "{:.4f}")
                teks = fmt.format(val) if pd.notna(val) else "-"
                sel_html.append(
                    f'<td class="num-val" style="text-align:right; padding:10px 12px; '
                    f"font-size:12.5px; font-weight:{bobot}; color:#0F172A; "
                    f"border-bottom:1px solid #F1F5F9; background:{bg}; "
                    f'white-space:nowrap;">{teks}</td>'
                )
            else:
                teks = html.escape(str(val))
                sel_html.append(
                    f'<td style="text-align:left; padding:10px 12px; font-size:12.5px; '
                    f"font-weight:{bobot}; color:#0F172A; border-bottom:1px solid #F1F5F9; "
                    f'background:{bg};">{teks}</td>'
                )
        baris_html.append(f"<tr>{''.join(sel_html)}</tr>")

    return rapikan_html(
        '<div style="overflow-x:auto; border:1px solid #E2E8F0; border-radius:10px; '
        'background:#FFFFFF;">'
        '<table style="width:100%; border-collapse:collapse;">'
        f"<thead><tr>{''.join(header_sel)}</tr></thead>"
        f"<tbody>{''.join(baris_html)}</tbody>"
        "</table></div>"
    )
