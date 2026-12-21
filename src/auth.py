"""Autentikasi login sederhana menggunakan st.secrets atau variabel lingkungan."""

from __future__ import annotations

import hashlib
import hmac
import os

import streamlit as st

from src.charts import rapikan_html
from src.form_schema import NILAI_DEFAULT

_SVG_LOGO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#FFFFFF" stroke-width="2.3" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<polyline points="2 12 6 12 9 4 13 20 16 12 22 12"></polyline></svg>'
)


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
    """Mengakhiri sesi login dan membersihkan data skrining sesi."""
    st.session_state["authenticated"] = False
    st.session_state["auth_email"] = ""
    st.session_state["hasil_skrining"] = None
    st.session_state["riwayat_skrining"] = []
    st.session_state["data_formulir"] = dict(NILAI_DEFAULT)
    st.session_state["auto_hitung_preset"] = False
    for kunci in list(st.session_state.keys()):
        if str(kunci).startswith("input_"):
            del st.session_state[kunci]


def render_halaman_login() -> None:
    """Merender halaman login biasa yang ringkas dan terpusat tanpa sidebar."""
    st.markdown(
        "<style>"
        'section[data-testid="stSidebar"],'
        '[data-testid="collapsedControl"],'
        '[data-testid="stSidebarCollapsedControl"]'
        "{display:none!important;}"
        "</style>",
        unsafe_allow_html=True,
    )
    kredensial = muat_kredensial()

    _, col_mid, _ = st.columns([1, 1.05, 1])
    with col_mid:
        st.markdown('<div style="height:clamp(1.5rem, 9vh, 5rem);"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                rapikan_html(
                    f"""
                    <div class="cs-login-head">
                      <div class="cs-sb-logo" style="width:42px; height:42px; margin:0 auto 12px;">{_SVG_LOGO}</div>
                      <div class="cs-title" style="font-size:1.22rem;">CardiovascularScreen</div>
                      <div class="cs-sub" style="margin-top:4px;">Masuk untuk melanjutkan</div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            if not kredensial:
                st.warning("Kredensial belum diatur di `.streamlit/secrets.toml` atau Secrets.")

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
                    "Masuk",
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
    """Mengembalikan True jika sesi terautentikasi, atau merender halaman login."""
    if st.session_state.get("authenticated", False):
        return True
    render_halaman_login()
    return False
