"""
Simulasi Rekonstruksi CT (Back Projection & Filtered Back Projection) — Streamlit
Jalankan:  streamlit run app.py
"""
import io

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from scipy.ndimage import map_coordinates
from scipy.fft import fft, ifft, fftfreq
from skimage.transform import radon, iradon, rotate

st.set_page_config(page_title="Simulasi Rekonstruksi CT", layout="wide")

# ======================================================================
# 1. Perpustakaan bentuk objek (koordinat lokal u,v dalam [-1,1])
# ======================================================================
SHAPES = {}


def register(name):
    def deco(fn):
        SHAPES[name] = fn
        return fn
    return deco


def _ellipse(u, v, A, a, b, x0, y0, phi_deg=0.0):
    p = np.deg2rad(phi_deg)
    dx, dy = u - x0, v - y0
    c, s = np.cos(p), np.sin(p)
    return A * (((dx * c + dy * s) / a) ** 2 + ((-dx * s + dy * c) / b) ** 2 <= 1)


@register("square")
def _square(u, v):
    return ((np.abs(u) <= 1) & (np.abs(v) <= 1)).astype(float)


@register("rectangle")
def _rectangle(u, v):
    return ((np.abs(u) <= 1) & (np.abs(v) <= 0.45)).astype(float)


@register("circle")
def _circle(u, v):
    return (u ** 2 + v ** 2 <= 1).astype(float)


@register("ellipse")
def _ellipse_shape(u, v):
    return _ellipse(u, v, 1.0, 1.0, 0.5, 0, 0)


@register("ring")
def _ring(u, v):
    r2 = u ** 2 + v ** 2
    return ((r2 <= 1) & (r2 >= 0.6 ** 2)).astype(float)


@register("triangle")
def _triangle(u, v):
    return ((v >= -1) & (np.abs(u) <= (1 - v) / 2)).astype(float)


@register("cross")
def _cross(u, v):
    return (((np.abs(u) <= 1) & (np.abs(v) <= 0.3)) |
            ((np.abs(u) <= 0.3) & (np.abs(v) <= 1))).astype(float)


@register("star")
def _star(u, v):
    r, t = np.hypot(u, v), np.arctan2(v, u)
    return (r <= 0.55 + 0.45 * np.cos(5 * t)).astype(float)


@register("square_with_disk")
def _square_with_disk(u, v):
    f = ((np.abs(u) <= 1) & (np.abs(v) <= 1)).astype(float)
    f[(u - 0.32) ** 2 + (v - 0.65) ** 2 <= 0.32 ** 2] = 2.0
    return f


@register("shepp_logan")
def _shepp_logan(u, v):
    E = [(1.0, .69, .92, 0, 0, 0),
         (-0.8, .6624, .874, 0, -.0184, 0),
         (-0.2, .11, .31, .22, 0, -18),
         (-0.2, .16, .41, -.22, 0, 18),
         (0.1, .21, .25, 0, .35, 0),
         (0.1, .046, .046, 0, .1, 0),
         (0.1, .046, .046, 0, -.1, 0),
         (0.1, .046, .023, -.08, -.605, 0),
         (0.1, .023, .023, 0, -.606, 0),
         (0.1, .023, .046, .06, -.605, 0)]
    f = np.zeros_like(u)
    for e in E:
        f += _ellipse(u, v, *e)
    return f


@register("bars")
def _bars(u, v):
    widths, gap = [0.20, 0.15, 0.10, 0.06, 0.04], 0.15
    total = sum(widths) + gap * (len(widths) - 1)
    pos, f = -total / 2, np.zeros_like(u)
    for w in widths:
        f += ((u >= pos) & (u <= pos + w) & (np.abs(v) <= 0.8))
        pos += w + gap
    return f


@register("blobs")
def _blobs(u, v):
    B = [(1.0, -0.4, 0.3, 0.18), (0.8, 0.5, 0.4, 0.12),
         (0.9, 0.1, -0.5, 0.22), (0.6, -0.6, -0.4, 0.10)]
    f = np.zeros_like(u)
    for A, x0, y0, s in B:
        f += A * np.exp(-((u - x0) ** 2 + (v - y0) ** 2) / (2 * s ** 2))
    return f


@register("multi_disk")
def _multi_disk(u, v):
    D = [(1.0, -0.5, 0.5, 0.35), (2.0, 0.5, 0.5, 0.25),
         (1.5, 0.0, -0.1, 0.20), (3.0, -0.4, -0.6, 0.15), (0.5, 0.55, -0.55, 0.30)]
    f = np.zeros_like(u)
    for A, x0, y0, r in D:
        f[(u - x0) ** 2 + (v - y0) ** 2 <= r ** 2] = A
    return f


def _custom(u, v, img):
    img = np.asarray(img, dtype=float)
    img = img / (img.max() if img.max() > 0 else 1)
    h, w = img.shape
    cols = (u + 1) / 2 * (w - 1)
    rows = (1 - (v + 1) / 2) * (h - 1)
    out = map_coordinates(img, [rows, cols], order=1, mode="constant", cval=0.0)
    out[(np.abs(u) > 1) | (np.abs(v) > 1)] = 0
    return out


# ======================================================================
# 2. Pembangkit objek, proyeksi, dan rekonstruksi
# ======================================================================
def make_object(name, n, size_mm, fov_mm, aspect, rot_deg, trans_mm, custom_img=None):
    ax = np.linspace(-1, 1, n)
    xv, yv = np.meshgrid(ax, ax)
    half = fov_mm / 2.0
    sx = size_mm / fov_mm
    sy = sx * aspect
    tx, ty = trans_mm[0] / half, trans_mm[1] / half
    phi = np.deg2rad(rot_deg)
    xs, ys = xv - tx, yv - ty
    u = (np.cos(phi) * xs + np.sin(phi) * ys) / sx
    v = (-np.sin(phi) * xs + np.cos(phi) * ys) / sy
    f = _custom(u, v, custom_img) if name == "custom" else SHAPES[name](u, v)
    r_max = float(np.hypot(xv[f > 0], yv[f > 0]).max()) if np.any(f > 0) else 0.0
    return f, xv, yv, r_max


def forward_project(img, thetas_deg, dr):
    rots = [rotate(img, th, order=1) for th in thetas_deg]
    return np.array([rt.sum(axis=0) * dr for rt in rots]).T


def back_project(sino, rs, thetas, xv, yv, dtheta_eff):
    f = np.zeros_like(xv)
    for i, t in enumerate(thetas):
        r = xv * np.cos(t) + yv * np.sin(t)
        f += np.interp(r, rs, sino[:, i], left=0.0, right=0.0)
    return f * dtheta_eff


def ramp_filter(sino, dr, filter_name="ramp"):
    n = sino.shape[0]
    n_pad = int(2 ** np.ceil(np.log2(2 * n)))
    P = fft(sino, n=n_pad, axis=0)
    nu = fftfreq(n_pad, d=dr)
    H = np.abs(nu)
    nu_max = np.abs(nu).max()
    w = {"ramp": np.ones_like(nu),
         "shepp-logan": np.sinc(nu / (2 * nu_max)),
         "cosine": np.cos(np.pi * nu / (2 * nu_max)),
         "hamming": 0.54 + 0.46 * np.cos(np.pi * nu / nu_max),
         "hann": 0.5 * (1 + np.cos(np.pi * nu / nu_max))}[filter_name]
    out = np.real(ifft(P * (H * w)[:, None], axis=0))
    return out[:n, :]


@st.cache_data(show_spinner="Menghitung sinogram dan rekonstruksi...")
def run_pipeline(name, n, size_mm, fov_mm, aspect, rot_deg, trans_mm,
                 start, end, step, filter_name, custom_img, with_skimage):
    image, xv, yv, r_max = make_object(name, n, size_mm, fov_mm, aspect,
                                       rot_deg, trans_mm, custom_img)
    thetas_deg = np.arange(start, end, step, dtype=float)
    thetas = np.deg2rad(thetas_deg)
    rs = xv[0, :]
    dr = rs[1] - rs[0]
    span = end - start
    dtheta_eff = np.deg2rad(step) * (180.0 / span if span > 180 else 1.0)

    p = forward_project(image, thetas_deg, dr)
    f_bp = back_project(p, rs, thetas, xv, yv, dtheta_eff)
    f_fbp = back_project(ramp_filter(p, dr, filter_name), rs, thetas, xv, yv, dtheta_eff)

    recon_sk = None
    if with_skimage:
        sino_sk = radon(image, theta=thetas_deg, circle=False)
        recon_sk = iradon(sino_sk, theta=thetas_deg, filter_name=filter_name,
                          circle=False, output_size=n)
    return dict(image=image, xv=xv, yv=yv, r_max=r_max, thetas_deg=thetas_deg,
                rs=rs, p=p, f_bp=f_bp, f_fbp=f_fbp, recon_sk=recon_sk)


# ======================================================================
# 3. Antarmuka
# ======================================================================
st.title("Simulasi Rekonstruksi CT: Back Projection & Filtered Back Projection")
st.caption("Objek → sinogram → back projection → filtered back projection. "
           "Atur objek, ukuran, sudut, dan translasi di sidebar.")

with st.sidebar:
    st.header("Objek")
    names = list(SHAPES.keys()) + ["custom"]
    obj = st.selectbox("Jenis objek", names, index=names.index("shepp_logan"))

    custom_img = None
    if obj == "custom":
        up = st.file_uploader("Unggah gambar (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if up is None:
            st.info("Unggah gambar untuk memakai objek custom.")
            st.stop()
        from PIL import Image
        custom_img = np.array(Image.open(up).convert("L"), dtype=float)

    st.header("Ukuran")
    fov_mm = st.slider("Ukuran FOV scanner (mm)", 50, 500, 200, 10)
    size_mm = st.slider("Ukuran objek (mm)", 10, 500, 120, 5)
    aspect = st.slider("Rasio tinggi/lebar objek", 0.2, 2.0, 1.0, 0.05)

    st.header("Rotasi & translasi objek")
    rot_deg = st.slider("Rotasi objek (derajat)", -180, 180, 0, 1)
    half = int(fov_mm // 2)
    tx = st.slider("Translasi x (mm)", -half, half, 0, 1)
    ty = st.slider("Translasi y (mm)", -half, half, 0, 1)

    st.header("Scanner")
    start = st.number_input("Sudut awal (derajat)", value=0, step=1)
    end = st.number_input("Sudut akhir (derajat, tidak termasuk)", value=180, step=5)
    step = st.number_input("Langkah sudut (derajat)", value=5.0, min_value=0.5, step=0.5)
    filter_name = st.selectbox("Filter FBP",
                               ["ramp", "shepp-logan", "cosine", "hamming", "hann"])

    st.header("Lainnya")
    n_pix = st.select_slider("Resolusi grid (piksel)", [128, 192, 256, 320, 384], value=256)
    with_sk = st.checkbox("Bandingkan dengan scikit-image", value=True)

if end <= start:
    st.error("Sudut akhir harus lebih besar dari sudut awal.")
    st.stop()
if size_mm > fov_mm * 1.5:
    st.warning("Ukuran objek jauh lebih besar dari FOV; sebagian besar objek akan di luar bidang pandang.")

res = run_pipeline(obj, n_pix, size_mm, fov_mm, aspect, rot_deg, (tx, ty),
                   float(start), float(end), float(step), filter_name,
                   custom_img, with_sk)

image, f_bp, f_fbp = res["image"], res["f_bp"], res["f_fbp"]
thetas_deg, rs, p = res["thetas_deg"], res["rs"], res["p"]
ext = [-fov_mm / 2, fov_mm / 2, -fov_mm / 2, fov_mm / 2]
span = end - start

# ----- status -----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah sudut", len(thetas_deg))
c2.metric("Rentang sudut", f"{span:.0f}°")
c3.metric("Jari-jari terjauh objek", f"{res['r_max'] * fov_mm / 2:.0f} mm")
c4.metric("RMSE FBP", f"{np.sqrt(np.mean((f_fbp - image) ** 2)):.4f}")

if res["r_max"] == 0:
    st.warning("Objek tidak terlihat di dalam FOV (terlalu kecil atau di luar FOV).")
elif res["r_max"] > 1.0:
    st.warning("Sebagian objek berada di luar lingkaran scan; rekonstruksi akan terpotong. "
           "Perkecil ukuran objek atau kurangi translasi.")
if span < 180:
    st.info("Rentang < 180° → limited-angle: rekonstruksi akan punya artefak.")
elif span > 180:
    st.info("Rentang > 180° → data redundan; bobot dikoreksi otomatis.")
if len(thetas_deg) < 20:
    st.info("Jumlah sudut sedikit → akan muncul artefak streak.")

th_circle = np.linspace(0, 2 * np.pi, 400)

tab1, tab2, tab3, tab4 = st.tabs(["Objek", "Sinogram", "Rekonstruksi", "Bandingkan skimage"])

# ----- tab objek -----
with tab1:
    ref, *_ = make_object(obj, n_pix, size_mm, fov_mm, aspect, 0.0, (0.0, 0.0), custom_img)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, im, ttl in zip(ax, [image, ref],
                          [f"Objek (rot={rot_deg}°, translasi=({tx},{ty}) mm)",
                           "Pembanding: tanpa rotasi/translasi"]):
        h = a.imshow(im, origin="lower", extent=ext, cmap="viridis")
        a.plot(fov_mm / 2 * np.cos(th_circle), fov_mm / 2 * np.sin(th_circle), "w--", lw=1)
        a.axhline(0, color="w", lw=0.4)
        a.axvline(0, color="w", lw=0.4)
        a.set_xlabel("x (mm)")
        a.set_ylabel("y (mm)")
        a.set_title(ttl, fontsize=10)
        plt.colorbar(h, ax=a, fraction=0.046)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Galeri semua objek bawaan"):
        gal = list(SHAPES.keys())
        cols = 5
        rows_ = int(np.ceil(len(gal) / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(3 * cols, 3 * rows_))
        for a in np.atleast_1d(axes).ravel():
            a.axis("off")
        for a, nm in zip(np.atleast_1d(axes).ravel(), gal):
            f_, *_ = make_object(nm, 160, 140, 200, 1.0, 0.0, (0.0, 0.0))
            a.imshow(f_, origin="lower", extent=[-1, 1, -1, 1], cmap="gray")
            a.set_title(nm)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ----- tab sinogram -----
with tab2:
    idx = st.slider("Pilih sudut scan untuk profil", 0, len(thetas_deg) - 1,
                    len(thetas_deg) // 2, format="indeks %d")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(rs * fov_mm / 2, p[:, idx])
    ax[0].set_xlabel("r (mm)")
    ax[0].set_ylabel(r"$\ln(I_0/I)$")
    ax[0].set_title(fr"Satu scan pada $\theta$ = {thetas_deg[idx]:.1f}°")
    h = ax[1].pcolormesh(thetas_deg, rs * fov_mm / 2, p, shading="auto")
    ax[1].axvline(thetas_deg[idx], color="w", lw=0.8, ls="--")
    ax[1].set_xlabel(r"$\theta$ (derajat)")
    ax[1].set_ylabel("r (mm)")
    ax[1].set_title("Sinogram")
    plt.colorbar(h, ax=ax[1])
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ----- tab rekonstruksi -----
with tab3:
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, im, ttl in zip(ax, [image, f_bp, f_fbp],
                          ["Objek asli", "Back projection biasa",
                           f"Filtered back projection ({filter_name})"]):
        h = a.imshow(im, origin="lower", extent=ext, cmap="viridis")
        a.set_title(ttl)
        a.set_xlabel("x (mm)")
        a.set_ylabel("y (mm)")
        plt.colorbar(h, ax=a, fraction=0.046)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    row = st.slider("Posisi profil horizontal y (mm)", -fov_mm // 2, fov_mm // 2,
                    int(ty), 1)
    mid = int(np.clip(round((row / (fov_mm / 2) + 1) / 2 * (n_pix - 1)), 0, n_pix - 1))
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(rs * fov_mm / 2, image[mid], "k", label="objek asli")
    ax.plot(rs * fov_mm / 2, f_fbp[mid], label="FBP")
    ax.plot(rs * fov_mm / 2, f_bp[mid], label="Back projection", alpha=0.6)
    ax.set_xlabel("x (mm)")
    ax.legend()
    ax.set_title(f"Profil horizontal di y = {row} mm")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    d1, d2, d3 = st.columns(3)
    buf = io.BytesIO()
    np.save(buf, f_fbp)
    d1.download_button("Unduh rekonstruksi FBP (.npy)", buf.getvalue(), "rekonstruksi_fbp.npy")
    buf = io.BytesIO()
    np.savetxt(buf, p, delimiter=",")
    d2.download_button("Unduh sinogram (.csv)", buf.getvalue(), "sinogram.csv")
    buf = io.BytesIO()
    plt.imsave(buf, f_fbp, origin="lower", cmap="viridis", format="png")
    d3.download_button("Unduh gambar FBP (.png)", buf.getvalue(), "rekonstruksi_fbp.png")

# ----- tab skimage -----
with tab4:
    if res["recon_sk"] is None:
        st.info("Aktifkan 'Bandingkan dengan scikit-image' di sidebar.")
    else:
        recon_sk = res["recon_sk"]
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        h = ax[0].imshow(f_fbp, origin="lower", extent=ext, cmap="viridis")
        ax[0].set_title("FBP buatan sendiri")
        plt.colorbar(h, ax=ax[0], fraction=0.046)
        h = ax[1].imshow(recon_sk, origin="lower", extent=ext, cmap="viridis")
        ax[1].set_title("FBP scikit-image (iradon)")
        plt.colorbar(h, ax=ax[1], fraction=0.046)
        h = ax[2].imshow(f_fbp - recon_sk, origin="lower", extent=ext, cmap="coolwarm")
        ax[2].set_title("Selisih")
        plt.colorbar(h, ax=ax[2], fraction=0.046)
        for a in ax:
            a.set_xlabel("x (mm)")
            a.set_ylabel("y (mm)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.write(f"RMSE terhadap objek asli — buatan sendiri: "
                 f"**{np.sqrt(np.mean((f_fbp - image) ** 2)):.4f}**, "
                 f"scikit-image: **{np.sqrt(np.mean((recon_sk - image) ** 2)):.4f}**")
