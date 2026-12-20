"""Gerbang autentikasi terbatas berbasis etika medis (st.secrets / env fallback)."""

from __future__ import annotations

import hashlib
import hmac
import os

import streamlit as st

from src.charts import rapikan_html
from src.form_schema import NILAI_DEFAULT


def muat_kredensial() -> dict[str, str]:
    """Memuat pasangan email -> kata sandi/hash dari st.secrets atau env var."""
    kredensial: dict[str, str] = {}
    try:
        auth_cfg = st.secrets.get("auth", {})
    except Exception:
        auth_cfg = {}

    if isinstance(auth_cfg, dict) or hasattr(auth_cfg, "get"):
        email_tunggal = str(auth_cfg.get("email", "")).strip().lower()
        sandi_tunggal = str(auth_cfg.get("password", ""))
        if email_tunggal and sandi_tunggal:
            kredensial[email_tunggal] = sandi_tunggal

        users = auth_cfg.get("users", {})
        if hasattr(users, "items"):
            for email_u, sandi_u in users.items():
                e_norm = str(email_u).strip().lower()
                if e_norm and str(sandi_u):
                    kredensial[e_norm] = str(sandi_u)

    if not kredensial:
        env_email = os.environ.get("CARDIO_AUTH_EMAIL", "").strip().lower()
        env_pass = os.environ.get("CARDIO_AUTH_PASSWORD", "")
        if env_email and env_pass:
            kredensial[env_email] = env_pass

    return kredensial


def verifikasi_login(
    email: str,
    password: str,
    kredensial: dict[str, str] | None = None,
) -> bool:
    """Memverifikasi kredensial dengan perbandingan constant-time."""
    daftar = kredensial if kredensial is not None else muat_kredensial()
    email_norm = email.strip().lower()
    if not email_norm or not password or email_norm not in daftar:
        return False

    target = daftar[email_norm]
    if target.startswith("sha256:"):
        digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
        return hmac.compare_digest(digest, target[7:].strip().lower())
    return hmac.compare_digest(password, target)


def logout_pengguna() -> None:
    """Mengakhiri sesi login dan menghapus data skrining lokal demi privasi."""
    st.session_state["authenticated"] = False
    st.session_state["auth_email"] = ""
    st.session_state["hasil_skrining"] = None
    st.session_state["riwayat_skrining"] = []
    st.session_state["data_formulir"] = dict(NILAI_DEFAULT)
    for kunci in list(st.session_state.keys()):
        if str(kunci).startswith("input_"):
            del st.session_state[kunci]


def render_halaman_login() -> None:
    """Merender gerbang login Editorial Clinical 2 kolom di desktop dan 1 kolom di mobile."""
    kredensial = muat_kredensial()

    st.markdown('<div class="cs-login-spacer"></div>', unsafe_allow_html=True)
    col_info, col_form = st.columns([1.15, 1], gap="large", vertical_alignment="center")

    with col_info:
        st.markdown(
            rapikan_html(
                """
                <div class="cs-login-aside">
                  <div class="cs-kicker">Akses Terbatas Uji Coba</div>
                  <h1 class="cs-brand-title" style="font-size:clamp(28px, 2.8vw, 36px) !important;">
                    CardiovascularScreen
                  </h1>
                  <p class="cs-hero-copy" style="margin-top:10px;">
                    Purwarupa skrining risiko penyakit jantung berbasis Multilayer Perceptron
                    dan SHAP pada data survei kesehatan CDC BRFSS 2022.
                  </p>
                  <div class="cs-panel-muted" style="margin-top:14px;">
                    <strong style="color:#181615; display:block; margin-bottom:4px;">
                      Pemberitahuan Etika Medis
                    </strong>
                    Akses aplikasi ini dibatasi khusus bagi penguji terundang untuk keperluan
                    evaluasi akademik dan demonstrasi model. Hasil indeks risiko bukan merupakan
                    diagnosis klinis dan tidak dimaksudkan untuk penggunaan mandiri oleh publik.
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    with col_form:
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    """
                    <div class="cs-sec-head">
                      <div class="cs-title">Masuk sebagai Penguji</div>
                      <div class="cs-sub">
                        Masukkan email dan kata sandi yang telah ditetapkan untuk membuka dashboard.
                      </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            if not kredensial:
                st.warning(
                    "Kredensial login belum dikonfigurasi. Tambahkan blok [auth] pada "
                    ".streamlit/secrets.toml atau menu Secrets saat deploy."
                )

            with st.form("form_login_penguji", border=False):
                email_in = st.text_input(
                    "Email",
                    placeholder="nama@contoh.com",
                    autocomplete="username",
                    key="login_email_input",
                )
                sandi_in = st.text_input(
                    "Kata Sandi",
                    type="password",
                    placeholder="Masukkan kata sandi",
                    autocomplete="current-password",
                    key="login_password_input",
                )
                dikirim = st.form_submit_button(
                    "Masuk ke Dashboard",
                    type="primary",
                    width="stretch",
                )

            if dikirim:
                if not email_in.strip() or not sandi_in:
                    st.error("Lengkapi email dan kata sandi terlebih dahulu.")
                elif verifikasi_login(email_in, sandi_in, kredensial):
                    st.session_state["authenticated"] = True
                    st.session_state["auth_email"] = email_in.strip().lower()
                    st.rerun()
                else:
                    st.error("Email atau kata sandi tidak sesuai.")


def wajib_login() -> bool:
    """Menjaga akses dashboard; mengembalikan True hanya jika sesi terautentikasi."""
    if st.session_state.get("authenticated", False):
        return True
    render_halaman_login()
    return False
