"""Komponen visualisasi klinis CardiovascularScreen (Cool Slate + Cardiac Crimson + Mint)."""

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
WARNA_SLATE = "#64748B"
WARNA_SUMBU_NOL = "#CBD5E1"
WARNA_BORDER = "#E2E8F0"
WARNA_TEKS = "#0F172A"
WARNA_SEKUNDER = "#475569"

_WARNA_ZONA: dict[str, tuple[str, str, str]] = {
    "rendah": ("#115E59", "#CCFBF1", "#0F766E"),
    "sedang": ("#92400E", "#FEF3C7", "#F59E0B"),
    "tinggi": ("#9F1239", "#FFE4E6", "#FDA4AF"),
}

_LABEL_SHAP_ID: dict[str, str] = {
    "Sex_Male": "Jenis Kelamin: Laki-laki",
    "ChestScan_Yes": "Riwayat CT atau Chest Scan: Ya",
    "HadAngina_Yes": "Riwayat Angina atau Koroner: Ya",
    "GeneralHealth_Excellent": "Kesehatan Umum: Prima",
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
    "HadCOPD_Yes": "Riwayat PPOK atau COPD: Ya",
    "PhysicalHealthDays": "Hari Sakit Fisik 30 Hari Terakhir",
}


def rapikan_html(teks: str) -> str:
    """Menghapus indentasi dan baris kosong agar HTML dirender utuh di Streamlit."""
    return "\n".join(baris.strip() for baris in teks.splitlines() if baris.strip())


def format_nama_fitur_global(nama_fitur: str) -> str:
    """Mengubah nama fitur encoded menjadi label klinis terbaca utuh."""
    if nama_fitur in _LABEL_SHAP_ID:
        return _LABEL_SHAP_ID[nama_fitur]
    return nama_fitur.replace("_Yes", ": Ya").replace("_No", ": Tidak").replace("_", " ")


def _badge_zona(label: str, kode_zona: str) -> str:
    teks_c, bg_c, border_c = _WARNA_ZONA.get(kode_zona, (WARNA_TEKS, "#F1F5F9", WARNA_BORDER))
    return (
        f'<span class="cs-badge" style="background:{bg_c}; border:1px solid {border_c}; '
        f'color:{teks_c};">{html.escape(label)}</span>'
    )


def buat_html_shap_bars(
    df_shap: pd.DataFrame,
    jumlah: int = 10,
    warna_batang: str = WARNA_AKSEN,
    ambang_dominan: float | None = None,
) -> str:
    """Satu komponen bar horizontal SHAP untuk Ringkasan dan Analisis SHAP."""
    df_top = df_shap.head(jumlah)
    if len(df_top) == 0:
        return '<div class="cs-sub">Data SHAP belum tersedia.</div>'

    nilai_maks = max(float(df_top["Mean_Abs_SHAP"].max()), 1e-6)
    baris: list[str] = []
    for idx, (_, row) in enumerate(df_top.iterrows(), start=1):
        nama_raw = str(row["Fitur"])
        label = html.escape(format_nama_fitur_global(nama_raw))
        nilai = float(row["Mean_Abs_SHAP"])
        lebar = min(100.0, max(2.0, (nilai / nilai_maks) * 100.0))
        dominan = ambang_dominan is None or nilai > ambang_dominan
        warna = warna_batang if dominan else WARNA_SLATE
        bobot = "600" if dominan and ambang_dominan is not None else "500"
        baris.append(
            '<div class="cs-bar-row">'
            f'<span class="num-val" style="color:{WARNA_SEKUNDER}; font-size:0.74rem;">{idx:02d}</span>'
            f'<span title="{html.escape(nama_raw)}" style="font-weight:{bobot}; overflow:hidden; '
            f'text-overflow:ellipsis; white-space:nowrap;">{label}</span>'
            '<div class="cs-bar-track">'
            f'<div class="cs-bar-fill" style="width:{lebar:.1f}%; background:{warna};"></div>'
            "</div>"
            f'<span class="num-val" style="text-align:right; font-weight:{bobot}; font-size:0.78rem;">'
            f"{nilai:.5f}</span></div>"
        )

    legenda = ""
    if ambang_dominan is not None:
        legenda = (
            f'<div style="display:flex; gap:18px; flex-wrap:wrap; margin-bottom:8px; '
            f'font-size:0.78rem; color:{WARNA_SEKUNDER};">'
            f'<span style="display:inline-flex; align-items:center; gap:6px;">'
            f'<span style="width:9px; height:9px; border-radius:2px; background:{warna_batang};"></span>'
            f"Pengaruh dominan, di atas {ambang_dominan:.3f}</span>"
            f'<span style="display:inline-flex; align-items:center; gap:6px;">'
            f'<span style="width:9px; height:9px; border-radius:2px; background:{WARNA_SLATE};"></span>'
            f"Faktor pendukung, hingga {ambang_dominan:.3f}</span></div>"
        )
    return rapikan_html(f"<div>{legenda}{''.join(baris)}</div>")


def buat_html_donut_deteksi(
    skenario: dict[str, Any],
    judul: str = "Cakupan Deteksi Ambang 0.37",
) -> str:
    """Merender kartu donut sensitivitas deteksi beserta rincian 4 sel confusion matrix."""
    keliling = 414.69
    tp, fn, tn, fp = int(skenario["tp"]), int(skenario["fn"]), int(skenario["tn"]), int(skenario["fp"])
    total_pos, total_neg = max(tp + fn, 1), max(tn + fp, 1)
    rec_pct, fn_pct = (tp / total_pos) * 100.0, (fn / total_pos) * 100.0
    spec_pct, fpr_pct = (tn / total_neg) * 100.0, (fp / total_neg) * 100.0
    p_tp = (tp / total_pos) * keliling
    p_fn = max(0.0, keliling - p_tp)

    svg = (
        '<svg viewBox="0 0 180 180" width="128" height="128" '
        'style="transform:rotate(-90deg); display:block;" aria-hidden="true">'
        '<circle cx="90" cy="90" r="66" fill="none" stroke="#F1F5F9" stroke-width="15"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="{WARNA_AKSEN}" stroke-width="15" '
        f'stroke-dasharray="{p_tp:.2f} {keliling:.2f}" stroke-dashoffset="0"></circle>'
        f'<circle cx="90" cy="90" r="66" fill="none" stroke="#CBD5E1" stroke-width="15" '
        f'stroke-dasharray="{p_fn:.2f} {keliling:.2f}" stroke-dashoffset="{-p_tp:.2f}"></circle>'
        "</svg>"
    )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-panel-head">
            <div>
              <div class="cs-title">{html.escape(judul)}</div>
              <div class="cs-sub">Proporsi deteksi pada {total_pos:,} kasus positif data uji</div>
            </div>
            <span class="cs-chip">Recall {rec_pct:.1f}%</span>
          </div>
          <div style="display:flex; align-items:center; justify-content:center; gap:20px;
                      flex-wrap:wrap; margin:10px 0 14px;">
            <div style="position:relative; width:128px; height:128px; flex-shrink:0;">
              {svg}
              <div style="position:absolute; inset:0; display:flex; flex-direction:column;
                          align-items:center; justify-content:center;">
                <span class="num-val" style="font-size:1.15rem; font-weight:700; color:{WARNA_TEKS};">
                  {rec_pct:.1f}%
                </span>
                <span style="font-size:0.72rem; color:{WARNA_SEKUNDER};">Recall</span>
              </div>
            </div>
            <div style="display:flex; flex-direction:column; gap:8px;">
              <div>
                <div style="color:{WARNA_SEKUNDER}; font-size:0.75rem;">Kasus terdeteksi</div>
                <div class="num-val" style="font-size:1.02rem; font-weight:700;">{tp:,} kasus</div>
              </div>
              <div>
                <div style="color:{WARNA_SEKUNDER}; font-size:0.75rem;">Kasus terlewat</div>
                <div class="num-val" style="font-size:0.95rem; font-weight:700; color:{WARNA_AKSEN};">
                  {fn:,} kasus &middot; {fn_pct:.1f}%
                </div>
              </div>
            </div>
          </div>
          <div style="border-top:1px solid {WARNA_BORDER}; padding-top:6px;">
            <div class="cs-ledger-row">
              <span class="cs-ledger-k">Spesifisitas pasien sehat</span>
              <span class="cs-ledger-v num-val">{spec_pct:.1f}% &middot; {tn:,}</span>
            </div>
            <div class="cs-ledger-row">
              <span class="cs-ledger-k">Alarm positif semu</span>
              <span class="cs-ledger-v num-val" style="color:{WARNA_SEKUNDER};">{fpr_pct:.1f}% &middot; {fp:,}</span>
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
            <div class="cs-surface">
              <div class="cs-panel-head">
                <div>
                  <div class="cs-title">Riwayat Skrining Sesi Ini</div>
                  <div class="cs-sub">Belum ada pemeriksaan yang dijalankan pada sesi aktif</div>
                </div>
                <span class="cs-chip">0 pasien</span>
              </div>
              <div class="cs-panel-muted">
                Buka tab <strong style="color:#0F172A;">Skrining Pasien</strong>, pilih contoh
                profil atau isi formulir kesehatan, lalu tekan
                <strong style="color:#0F172A;">Hitung Skor Risiko</strong>.
              </div>
            </div>
            """
        )

    terakhir = riwayat[0]
    badge_terakhir = _badge_zona(str(terakhir["zona_label"]), str(terakhir["zona_kode"]))
    faktor_html = "".join(
        '<div class="cs-ledger-row" style="padding:6px 0;">'
        f'<span>{html.escape(str(lbl))}</span>'
        f'<span class="num-val" style="font-weight:600; color:'
        f'{WARNA_PENDORONG if val >= 0 else WARNA_PROTEKTIF};">{val:+.4f}</span></div>'
        for lbl, val in terakhir.get("faktor_utama_2", [])
    )
    baris_tabel = "".join(
        "<tr>"
        f'<td class="num-val" style="color:{WARNA_SEKUNDER};">{item["nomor"]}</td>'
        f'<td class="num-val" style="color:{WARNA_SEKUNDER}; white-space:nowrap;">{html.escape(item["waktu"])}</td>'
        f'<td style="font-weight:500;">{html.escape(item["profil_ringkas"])}</td>'
        f'<td class="num-val" style="text-align:right; font-weight:600;">{item["skor_risiko"]:.4f}</td>'
        f'<td style="text-align:center;">{_badge_zona(str(item["zona_label"]), str(item["zona_kode"]))}</td>'
        f'<td style="color:{WARNA_SEKUNDER};">{html.escape(str(item["pendorong_utama"]))}</td>'
        "</tr>"
        for item in riwayat
    )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-panel-head">
            <div>
              <div class="cs-title">Riwayat Skrining Sesi Ini</div>
              <div class="cs-sub">Tersimpan lokal pada sesi browser aktif</div>
            </div>
            <span class="cs-chip">{len(riwayat)} pasien</span>
          </div>
          <div class="cs-panel-muted" style="margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap;">
              <div>
                <div class="num-val" style="font-size:0.74rem; color:{WARNA_SEKUNDER};">
                  Pasien #{terakhir["nomor"]} &middot; {html.escape(terakhir["waktu"])}
                </div>
                <div style="font-size:0.9rem; font-weight:600; color:{WARNA_TEKS}; margin-top:2px;">
                  {html.escape(terakhir["profil_ringkas"])}
                </div>
              </div>
              <div style="display:flex; align-items:center; gap:10px;">
                <span class="num-val" style="font-size:1.15rem; font-weight:700; color:{WARNA_TEKS};">
                  {terakhir["skor_risiko"]:.4f}
                </span>
                {badge_terakhir}
              </div>
            </div>
            <div style="margin:6px 0 8px;">{html.escape(terakhir["rekomendasi"])}</div>
            {f'<div style="border-top:1px solid {WARNA_BORDER}; padding-top:4px;">{faktor_html}</div>' if faktor_html else ''}
          </div>
          <div class="cs-table-wrap">
            <table class="cs-table" style="min-width:520px;">
              <thead>
                <tr>
                  <th style="text-align:left;">No</th>
                  <th style="text-align:left;">Jam</th>
                  <th style="text-align:left;">Profil Pasien</th>
                  <th style="text-align:right;">Skor</th>
                  <th style="text-align:center;">Zona</th>
                  <th style="text-align:left;">Pendorong Utama</th>
                </tr>
              </thead>
              <tbody>{baris_tabel}</tbody>
            </table>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_sesi(riwayat: list[dict[str, Any]]) -> str:
    """Merender ringkasan jumlah pasien sesi aktif berdasarkan 3 zona risiko."""
    jml_r = sum(1 for r in riwayat if r["zona_kode"] == "rendah")
    jml_s = sum(1 for r in riwayat if r["zona_kode"] == "sedang")
    jml_t = sum(1 for r in riwayat if r["zona_kode"] == "tinggi")
    skor_txt = f"{riwayat[0]['skor_risiko']:.4f}" if riwayat else "-"
    zona_txt = html.escape(riwayat[0]["zona_label"]) if riwayat else "Belum ada"

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-panel-head">
            <div class="cs-title">Ringkasan Sesi Skrining</div>
            <span class="cs-chip">Total {len(riwayat)}</span>
          </div>
          <div class="cs-ledger-row" style="margin-bottom:10px;">
            <span class="cs-ledger-k">Skor pemeriksaan terakhir</span>
            <span class="cs-ledger-v num-val">{skor_txt} &middot; {zona_txt}</span>
          </div>
          <div class="cs-grid-3" style="gap:8px; text-align:center;">
            <div style="background:#CCFBF1; border:1px solid #0F766E; border-radius:6px; padding:8px;">
              <div class="num-val" style="font-size:1.08rem; font-weight:700; color:#115E59;">{jml_r}</div>
              <div style="font-size:0.74rem; font-weight:600; color:#115E59;">Rendah</div>
            </div>
            <div style="background:#FEF3C7; border:1px solid #F59E0B; border-radius:6px; padding:8px;">
              <div class="num-val" style="font-size:1.08rem; font-weight:700; color:#92400E;">{jml_s}</div>
              <div style="font-size:0.74rem; font-weight:600; color:#92400E;">Sedang</div>
            </div>
            <div style="background:#FFE4E6; border:1px solid #FDA4AF; border-radius:6px; padding:8px;">
              <div class="num-val" style="font-size:1.08rem; font-weight:700; color:#9F1239;">{jml_t}</div>
              <div style="font-size:0.74rem; font-weight:600; color:#9F1239;">Tinggi</div>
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
    """Merender kartu laporan skor risiko MLP Tuned dengan skala ambang OOF."""
    thr_s, thr_t = float(zona["threshold_sedang"]), float(zona["threshold_tinggi"])
    p_rendah = (thr_s / batas_skala_maks) * 100.0
    p_sedang = ((thr_t - thr_s) / batas_skala_maks) * 100.0
    p_tinggi = max(0.0, 100.0 - p_rendah - p_sedang)
    pos_skor = min(max(skor_risiko / batas_skala_maks, 0.01), 0.99) * 100.0

    kode = str(zona.get("kode", "rendah"))
    warna_teks = _WARNA_ZONA.get(kode, (WARNA_TEKS, "#F1F5F9", WARNA_BORDER))[0]
    badge = _badge_zona(str(zona["label"]), kode)
    profil_html = (
        f'<div class="cs-sub" style="margin:0 0 10px 0;">{html.escape(profil_chip)}</div>'
        if profil_chip
        else ""
    )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div class="cs-panel-head">
            <div class="cs-title">Indeks Risiko Penyakit Jantung</div>
            {badge}
          </div>
          {profil_html}
          <div style="display:flex; align-items:baseline; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            <div class="num-val" style="font-size:2.1rem; font-weight:700; line-height:1.05; color:{warna_teks};">
              {skor_risiko:.4f}
            </div>
            <div style="font-size:0.8rem; color:{WARNA_SEKUNDER};">
              Ambang OOF <strong class="num-val" style="color:{WARNA_TEKS};">{thr_s:.2f} / {thr_t:.2f}</strong>
            </div>
          </div>
          <div style="margin:8px 0 6px;">
            <div style="position:relative; height:10px; width:100%; border-radius:999px; display:flex;
                        background:#F1F5F9; border:1px solid #CBD5E1;">
              <div style="width:{p_rendah:.2f}%; background:#99F6E4; border-right:1.5px solid #0F766E; height:100%; border-radius:999px 0 0 999px;"></div>
              <div style="width:{p_sedang:.2f}%; background:#FDE68A; border-right:1.5px solid #92400E; height:100%;"></div>
              <div style="width:{p_tinggi:.2f}%; background:#FECDD3; height:100%; border-radius:0 999px 999px 0;"></div>
              <div style="position:absolute; left:calc({pos_skor:.2f}% - 5px); top:-5px; width:10px; height:18px;
                          background:{WARNA_TEKS}; border-radius:3px; border:2px solid #FFFFFF;"
                   title="Skor Pasien: {skor_risiko:.4f}"></div>
            </div>
            <div class="num-val" style="position:relative; height:18px; margin-top:6px; font-size:0.72rem; color:{WARNA_SEKUNDER};">
              <span style="position:absolute; left:0;">0.00</span>
              <span style="position:absolute; left:{p_rendah:.2f}%; transform:translateX(-50%); font-weight:600;">{thr_s:.2f}</span>
              <span style="position:absolute; left:{p_rendah + p_sedang:.2f}%; transform:translateX(-50%); color:{WARNA_TEKS}; font-weight:600;">{thr_t:.2f}</span>
              <span style="position:absolute; right:0;">{batas_skala_maks:.2f}+</span>
            </div>
          </div>
          <div class="cs-panel-muted" style="margin-top:12px;">
            <strong style="color:{WARNA_TEKS}; display:block; margin-bottom:2px;">Rekomendasi Klinis</strong>
            {html.escape(str(zona["rekomendasi"]))}
          </div>
        </div>
        """
    )


def buat_grafik_shap_lokal(df_shap_top: pd.DataFrame) -> plt.Figure:
    """Membuat diverging horizontal bar chart SHAP lokal (Crimson vs Teal)."""
    df_plot = df_shap_top.iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=160, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    nilai = df_plot["Nilai_SHAP"].to_numpy(dtype=float)
    labels = [
        (t if len(t) <= 36 else f"{t[:35].rstrip()}...")
        for t in (" ".join(str(x).split()) for x in df_plot["Label_Fitur"])
    ]
    warna = [WARNA_PENDORONG if v >= 0 else WARNA_PROTEKTIF for v in nilai]
    pos_y = np.arange(len(df_plot))

    ax.barh(pos_y, nilai, height=0.55, color=warna, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=WARNA_SUMBU_NOL, linewidth=1.1, zorder=4)

    maks_abs = max(float(np.max(np.abs(nilai))), 0.01)
    ax.set_xlim(-(maks_abs * 1.5), maks_abs * 1.5)
    ax.margins(y=0.06)

    for y_idx, val in enumerate(nilai):
        offset = maks_abs * 0.04
        ax.text(
            val + offset if val >= 0 else val - offset,
            y_idx,
            f"{val:+.4f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8.2,
            fontweight="bold",
            color=WARNA_PENDORONG if val >= 0 else WARNA_PROTEKTIF,
        )

    ax.set_yticks(pos_y)
    ax.set_yticklabels(labels, fontsize=8.4, color=WARNA_TEKS)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=7.8, colors=WARNA_SEKUNDER)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, color=WARNA_BORDER, zorder=0)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color(WARNA_BORDER)
    ax.set_xlabel(
        "Arah kontribusi SHAP: kiri menurunkan risiko, kanan menaikkan risiko",
        fontsize=8.0,
        color=WARNA_SEKUNDER,
        labelpad=8,
    )
    fig.tight_layout(pad=1.0)
    return fig


def buat_html_ringkasan_faktor_shap(
    pendorong: list[dict[str, Any]],
    protektif: list[dict[str, Any]],
    durasi_ms: float,
) -> str:
    """Merender ringkasan 3 faktor pendorong dan 3 faktor protektif beserta disclaimer."""
    def _daftar(items: list[dict[str, Any]], warna: str, kosong: str) -> str:
        if not items:
            return f'<div class="cs-sub">{kosong}</div>'
        return "".join(
            '<div class="cs-ledger-row" style="padding:6px 0;">'
            f'<span>{html.escape(str(i["Label_Fitur"]))}</span>'
            f'<span class="num-val" style="font-weight:600; color:{warna}; white-space:nowrap;">'
            f'{float(i["Nilai_SHAP"]):+.4f}</span></div>'
            for i in items[:3]
        )

    return rapikan_html(
        f"""
        <div class="cs-surface">
          <div style="margin-bottom:12px;">
            <div class="cs-title" style="font-size:0.9rem; margin-bottom:4px;">Tiga Pendorong Risiko Terkuat</div>
            {_daftar(pendorong, WARNA_PENDORONG, "Tidak ada faktor pendorong dominan.")}
          </div>
          <div style="margin-bottom:12px;">
            <div class="cs-title" style="font-size:0.9rem; margin-bottom:4px;">Tiga Faktor Protektif Terkuat</div>
            {_daftar(protektif, WARNA_PROTEKTIF, "Tidak ada faktor protektif dominan.")}
          </div>
          <div class="cs-panel-muted" style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; font-size:0.78rem;">
            <div style="flex:1; min-width:200px;">
              <strong style="color:{WARNA_TEKS};">Disclaimer Medis:</strong> Alat bantu skrining awal
              berbasis survei CDC BRFSS 2022, bukan pengganti diagnosis dokter.
            </div>
            <span class="num-val" style="font-size:0.74rem; white-space:nowrap;">{durasi_ms:.1f} ms</span>
          </div>
        </div>
        """
    )


def buat_html_ringkasan_kalibrasi(
    metrik_kalibrasi: list[dict[str, Any]],
    brier_mlp: float,
    brier_rf: float,
) -> str:
    """Merender ringkasan kalibrasi dan rincian 4 sel confusion matrix data uji."""
    baris_cm = "".join(
        f'<tr class="{"cs-row-hi" if row.get("aktif") else ""}">'
        f'<td>{html.escape(str(row["skenario"]).replace(" \u2014 ", " - "))}</td>'
        f'<td class="num-val" style="text-align:right;">{int(row["tn"]):,}</td>'
        f'<td class="num-val" style="text-align:right; color:{WARNA_SEKUNDER};">{int(row["fp"]):,}</td>'
        f'<td class="num-val" style="text-align:right; color:{WARNA_SEKUNDER};">{int(row["fn"]):,}</td>'
        f'<td class="num-val" style="text-align:right; font-weight:600;">{int(row["tp"]):,}</td>'
        "</tr>"
        for row in metrik_kalibrasi
    )

    aktif = next((r for r in metrik_kalibrasi if r.get("aktif")), metrik_kalibrasi[1])
    tn, fp, fn, tp = int(aktif["tn"]), int(aktif["fp"]), int(aktif["fn"]), int(aktif["tp"])
    spec_pct = (tn / max(tn + fp, 1)) * 100.0
    npv_pct = (tn / max(tn + fn, 1)) * 100.0
    prev_pct = ((tp + fn) / max(tn + fp + fn + tp, 1)) * 100.0
    selisih = brier_rf - brier_mlp

    return rapikan_html(
        f"""
        <div style="display:flex; flex-direction:column; gap:12px;">
          <div class="cs-panel-head" style="margin-bottom:0;">
            <div>
              <div class="cs-title">Ringkasan Kalibrasi dan Deteksi Data Uji</div>
              <div class="cs-sub">Rincian TN, FP, FN, dan TP pada 49,203 responden uji</div>
            </div>
            <span class="cs-chip">Brier {brier_mlp:.4f}</span>
          </div>
          <div class="cs-table-wrap">
            <table class="cs-table">
              <thead>
                <tr>
                  <th style="text-align:left;">Titik Operasi</th>
                  <th style="text-align:right;">TN</th>
                  <th style="text-align:right;">FP</th>
                  <th style="text-align:right;">FN</th>
                  <th style="text-align:right;">TP</th>
                </tr>
              </thead>
              <tbody>{baris_cm}</tbody>
            </table>
          </div>
          <div class="cs-grid-3" style="gap:8px;">
            <div class="cs-panel-muted" style="padding:9px 11px;">
              <div style="font-size:0.74rem;">Spesifisitas</div>
              <div class="num-val" style="font-size:1.02rem; font-weight:700; color:{WARNA_TEKS};">{spec_pct:.1f}%</div>
            </div>
            <div class="cs-panel-muted" style="padding:9px 11px;">
              <div style="font-size:0.74rem;">NPV</div>
              <div class="num-val" style="font-size:1.02rem; font-weight:700; color:{WARNA_TEKS};">{npv_pct:.1f}%</div>
            </div>
            <div class="cs-panel-muted" style="padding:9px 11px;">
              <div style="font-size:0.74rem;">Prevalensi Uji</div>
              <div class="num-val" style="font-size:1.02rem; font-weight:700; color:{WARNA_TEKS};">{prev_pct:.2f}%</div>
            </div>
          </div>
          <div class="cs-panel-muted">
            <strong style="color:{WARNA_TEKS}; display:block; margin-bottom:2px;">Interpretasi Kalibrasi</strong>
            MLP Tuned mencatat Brier Score lebih rendah di angka
            <strong class="num-val" style="color:{WARNA_TEKS};">{brier_mlp:.4f}</strong> dibanding Random Forest
            <strong class="num-val" style="color:{WARNA_TEKS};">{brier_rf:.4f}</strong>, selisih {selisih:.4f}.
            Focal Loss tanpa SMOTE menjaga pemusatan skor kasus positif sehingga ambang skrining
            <strong class="num-val" style="color:{WARNA_TEKS};">0.37</strong> mendeteksi
            <strong class="num-val" style="color:{WARNA_TEKS};">{tp:,}</strong> dari
            <strong class="num-val" style="color:{WARNA_TEKS};">{tp + fn:,}</strong> kasus positif nyata.
          </div>
        </div>
        """
    )


def buat_tabel_html_publikasi(
    df: pd.DataFrame,
    kolom_angka: list[str],
    indeks_sorotan: set[int] | None = None,
    format_desimal: dict[str, str] | None = None,
) -> str:
    """Merender tabel evaluasi bersih dengan sorotan aksen halus."""
    sorotan = indeks_sorotan or set()
    fmt_map = format_desimal or {}
    thead = "".join(
        f'<th style="text-align:{"right" if kol in kolom_angka else "left"};">{html.escape(str(kol))}</th>'
        for kol in df.columns
    )
    tbody_rows = []
    for idx, (_, row) in enumerate(df.iterrows()):
        cls = ' class="cs-row-hi"' if idx in sorotan else ""
        cells = []
        for kol in df.columns:
            val = row[kol]
            if kol in kolom_angka:
                teks = fmt_map.get(kol, "{:.4f}").format(val) if pd.notna(val) else "-"
                cells.append(f'<td class="num-val" style="text-align:right; white-space:nowrap;">{teks}</td>')
            else:
                teks = (
                    str(val)
                    .replace(" \u2014 ", " - ")
                    .replace(" (t = ", ", ambang ")
                    .replace(")", "")
                )
                cells.append(f"<td>{html.escape(teks)}</td>")
        tbody_rows.append(f"<tr{cls}>{''.join(cells)}</tr>")

    return rapikan_html(
        f'<div class="cs-table-wrap"><table class="cs-table">'
        f'<thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table></div>'
    )
