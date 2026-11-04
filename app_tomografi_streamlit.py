# -*- coding: utf-8 -*-
"""Simulator Tomografi Translasi–Rotasi 2D (Streamlit)."""
import math
from io import BytesIO, StringIO

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image
from skimage.transform import iradon, iradon_sart, radon, resize

st.set_page_config(page_title="Simulator Tomografi Translasi–Rotasi 2D", layout="wide")
st.title("Simulator Tomografi Translasi–Rotasi 2D")
st.caption("Simulator pendidikan 2D dengan berkas paralel dan hukum atenuasi Beer–Lambert.")

def make_object(n, shapes, background_mu=0.0):
    """Membuat matriks koefisien atenuasi mu[y, x] dari bentuk geometris."""
    coords = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(coords, coords)
    obj = np.full((n, n), float(background_mu), dtype=float)

    for shape in shapes:
        dx = xx - float(shape["cx"])
        dy = yy - float(shape["cy"])
        w = max(float(shape["width"]), 1e-6)
        h = max(float(shape["height"]), 1e-6)
        kind = shape["kind"]

        if kind == "Lingkaran":
            inside = dx**2 + dy**2 <= (w / 2.0) ** 2
        elif kind == "Elips":
            inside = (dx / (w / 2.0))**2 + (dy / (h / 2.0))**2 <= 1.0
        else:  # Persegi panjang
            inside = (np.abs(dx) <= w / 2.0) & (np.abs(dy) <= h / 2.0)

        # Bentuk yang ditambahkan belakangan menimpa nilai bentuk sebelumnya.
        obj[inside] = float(shape["mu"])
    return obj

def simulate_tomography(
    object_mu,
    beam_angle_initial=0.0,
    translation_relative_angle=90.0,
    rotation_start=0,
    rotation_end=180,
    rotation_step=2,
    n_translations=128,
    intensity_0=20000,
    add_noise=False,
    noise_seed=42,
    reconstruction_method="FBP",
    sart_iterations=3,
):
    """Menghitung proyeksi, intensitas Beer-Lambert, sinogram, dan rekonstruksi."""
    n = object_mu.shape[0]
    if object_mu.shape != (n, n):
        raise ValueError("Objek harus berupa matriks persegi (N x N).")
    if rotation_end <= rotation_start:
        raise ValueError("Sudut rotasi akhir harus lebih besar daripada sudut awal.")

    rotation_offsets = np.arange(rotation_start, rotation_end, rotation_step, dtype=float)
    if rotation_offsets.size < 2:
        raise ValueError("Rentang rotasi menghasilkan kurang dari dua sudut. Perbesar rentang atau kecilkan langkah rotasi.")

    beam_angles = float(beam_angle_initial) + rotation_offsets
    # Konvensi radon: theta menunjukkan normal terhadap lintasan sinar.
    theta_radon = beam_angles - 90.0

    projection_integrals_all = radon(
        object_mu, theta=theta_radon, circle=False, preserve_range=True
    )
    n_detector_full = projection_integrals_all.shape[0]
    dx = 2.0 / (n - 1)
    n_translations = int(np.clip(n_translations, 2, n_detector_full))
    center_detector = n_detector_full // 2
    max_offset = min(center_detector, n_detector_full - 1 - center_detector) * dx
    translation_positions = np.linspace(-max_offset, max_offset, n_translations)

    relative_rad = math.radians(float(translation_relative_angle))
    projection_offsets = -translation_positions * math.sin(relative_rad)
    detector_coordinates = center_detector + projection_offsets / dx
    detector_grid = np.arange(n_detector_full, dtype=float)

    sampled_integrals = np.empty((n_translations, len(beam_angles)), dtype=float)
    for j in range(len(beam_angles)):
        sampled_integrals[:, j] = np.interp(
            detector_coordinates, detector_grid, projection_integrals_all[:, j]
        )

    intensity_expected = float(intensity_0) * np.exp(
        -np.clip(sampled_integrals * dx, 0.0, 80.0)
    )
    if add_noise:
        rng = np.random.default_rng(int(noise_seed))
        intensity_measured = rng.poisson(np.maximum(intensity_expected, 0.0)).astype(float)
    else:
        intensity_measured = intensity_expected.copy()

    intensity_ratio = np.clip(intensity_measured / float(intensity_0), 1e-8, 1.0)
    projection_measured = -np.log(intensity_ratio)

    # Pemetaan kembali data pada grid detektor penuh untuk algoritma iradon.
    projection_for_reconstruction = np.empty_like(projection_integrals_all, dtype=float)
    order = np.argsort(detector_coordinates)
    sorted_coordinates = detector_coordinates[order]
    for j in range(len(beam_angles)):
        projection_for_reconstruction[:, j] = np.interp(
            detector_grid,
            sorted_coordinates,
            projection_measured[order, j] / dx,
        )

    if reconstruction_method.upper() == "FBP":
        reconstruction = iradon(
            projection_for_reconstruction,
            theta=theta_radon,
            output_size=n,
            filter_name="ramp",
            circle=False,
            preserve_range=True,
        )
    elif reconstruction_method.upper() == "SART":
        sart_size = projection_for_reconstruction.shape[0]
        reconstruction_sart = np.zeros((sart_size, sart_size), dtype=float)
        for _ in range(int(sart_iterations)):
            reconstruction_sart = iradon_sart(
                projection_for_reconstruction,
                theta=theta_radon,
                image=reconstruction_sart,
                relaxation=0.15,
            )
        crop_start = (sart_size - n) // 2
        reconstruction = reconstruction_sart[crop_start:crop_start+n, crop_start:crop_start+n]
    else:
        raise ValueError("Metode rekonstruksi harus FBP atau SART.")

    rmse = float(np.sqrt(np.mean((object_mu - reconstruction) ** 2)))
    return {
        "object_mu": object_mu,
        "beam_angles": beam_angles,
        "theta_radon": theta_radon,
        "translation_positions": translation_positions,
        "projection_offsets": projection_offsets,
        "detector_coordinates": detector_coordinates,
        "intensity_expected": intensity_expected,
        "intensity_measured": intensity_measured,
        "projection_measured": projection_measured,
        "reconstruction": reconstruction,
        "rmse": rmse,
        "dx": dx,
    }

def load_uploaded_object(uploaded_file, n, mu_scale=1.2, invert=False):
    """Membaca citra yang diunggah melalui Streamlit menjadi peta atenuasi."""
    if uploaded_file is None:
        raise ValueError("Pilih file citra terlebih dahulu.")
    image = Image.open(uploaded_file).convert("L")
    array = np.flipud(np.asarray(image, dtype=float)) / 255.0
    if invert:
        array = 1.0 - array
    array = resize(array, (n, n), order=1, anti_aliasing=True, preserve_range=True)
    return np.clip(array, 0.0, 1.0) * float(mu_scale)


def render_results(result, selected_angle_fraction=0.0, selected_translation_fraction=0.5,
                   method="FBP", add_noise=False):
    """Menampilkan hasil simulasi di Streamlit."""
    obj = result["object_mu"]
    angles = result["beam_angles"]
    positions = result["translation_positions"]
    intensity_expected = result["intensity_expected"]
    intensity_measured = result["intensity_measured"]
    proj = result["projection_measured"]
    recon = result["reconstruction"]

    j = int(round(float(selected_angle_fraction) * (len(angles) - 1)))
    i = int(round(float(selected_translation_fraction) * (len(positions) - 1)))
    beta = float(angles[j])
    theta = float(result["theta_radon"][j])
    offset_s = float(result["projection_offsets"][i])
    x0 = offset_s * math.cos(math.radians(theta))
    y0 = offset_s * math.sin(math.radians(theta))
    ray_dx = -math.sin(math.radians(theta))
    ray_dy = math.cos(math.radians(theta))

    c1, c2, c3 = st.columns(3)
    c1.metric("Resolusi objek", f"{obj.shape[0]} × {obj.shape[1]}")
    c2.metric("Jumlah sudut", str(len(angles)))
    c3.metric("RMSE", f"{result['rmse']:.6f}")
    st.write(
        f"**Metode:** {method} · **Posisi translasi:** {positions[i]:.3f} · "
        f"**Sudut terpilih:** β = {beta:.2f}° · **Proyeksi:** {proj[i, j]:.5f} · "
        f"**Intensitas detektor:** {intensity_measured[i, j]:.1f}"
    )

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax[0, 0].imshow(obj, cmap="gray", origin="lower", extent=(-1, 1, -1, 1), interpolation="nearest")
    t = np.linspace(-2.2, 2.2, 300)
    ax[0, 0].plot(x0 + t * ray_dx, y0 + t * ray_dy, linewidth=1.8, label="Lintasan sinar")
    ax[0, 0].annotate("", xy=(x0 + 0.35*ray_dx, y0 + 0.35*ray_dy),
                      xytext=(x0 - 0.35*ray_dx, y0 - 0.35*ray_dy),
                      arrowprops={"arrowstyle": "->", "linewidth": 2})
    ax[0, 0].set_title(f"Objek & lintasan sinar (β={beta:.1f}°)")
    ax[0, 0].set_xlabel("x"); ax[0, 0].set_ylabel("y")
    ax[0, 0].set_xlim(-1.05, 1.05); ax[0, 0].set_ylim(-1.05, 1.05)
    ax[0, 0].legend(loc="upper right")

    idx = np.arange(len(positions))
    ax[0, 1].plot(idx, intensity_expected[:, j], label="Intensitas ideal", linewidth=2)
    if add_noise:
        ax[0, 1].scatter(idx, intensity_measured[:, j], s=14, label="Intensitas terukur (Poisson)")
    else:
        ax[0, 1].plot(idx, intensity_measured[:, j], "--", label="Intensitas terukur")
    ax[0, 1].axvline(i, linestyle=":", linewidth=1.4, label="Posisi terpilih")
    ax[0, 1].set_title("Intensitas detektor")
    ax[0, 1].set_xlabel("Indeks posisi translasi"); ax[0, 1].set_ylabel("Hitungan relatif")
    ax[0, 1].legend(); ax[0, 1].grid(alpha=0.25)

    im = ax[0, 2].imshow(proj, cmap="magma", aspect="auto", origin="lower")
    ax[0, 2].set_title("Sinogram: -ln(I/I₀)")
    ax[0, 2].set_xlabel("Indeks sudut rotasi"); ax[0, 2].set_ylabel("Indeks translasi")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)

    im = ax[1, 0].imshow(intensity_measured, cmap="viridis", aspect="auto", origin="lower")
    ax[1, 0].set_title("Intensitas diterima detektor")
    ax[1, 0].set_xlabel("Indeks sudut rotasi"); ax[1, 0].set_ylabel("Indeks translasi")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046)

    im = ax[1, 1].imshow(obj, cmap="gray", origin="lower", extent=(-1, 1, -1, 1))
    ax[1, 1].set_title("Objek awal: μ(x,y)")
    ax[1, 1].set_xlabel("x"); ax[1, 1].set_ylabel("y")
    fig.colorbar(im, ax=ax[1, 1], fraction=0.046)

    im = ax[1, 2].imshow(recon, cmap="gray", origin="lower", extent=(-1, 1, -1, 1))
    ax[1, 2].set_title(f"Rekonstruksi {method} (RMSE={result['rmse']:.5f})")
    ax[1, 2].set_xlabel("x"); ax[1, 2].set_ylabel("y")
    fig.colorbar(im, ax=ax[1, 2], fraction=0.046)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    sino_csv = StringIO()
    np.savetxt(sino_csv, proj, delimiter=",")
    recon_csv = StringIO()
    np.savetxt(recon_csv, recon, delimiter=",")
    d1, d2 = st.columns(2)
    d1.download_button("Unduh sinogram CSV", data=sino_csv.getvalue(),
                       file_name="sinogram_proyeksi.csv", mime="text/csv")
    d2.download_button("Unduh citra rekonstruksi CSV", data=recon_csv.getvalue(),
                       file_name="citra_rekonstruksi.csv", mime="text/csv")


# --------------------------
# Kontrol pengguna di Streamlit
# --------------------------
st.sidebar.header("Pengaturan simulator")
source_mode = st.sidebar.selectbox("Sumber objek", ["Bentuk geometris", "Unggah citra grayscale"])
n = st.sidebar.selectbox("Resolusi N", [64, 96, 128, 160, 192, 256], index=2)
background_mu = st.sidebar.slider("Atenuasi latar μ", 0.0, 1.0, 0.0, 0.05)
upload_scale = 1.2
invert_image = False
uploaded_file = None
shapes = []

if source_mode == "Bentuk geometris":
    st.sidebar.caption("Aktifkan dan atur hingga empat bentuk; bentuk berikutnya menimpa bentuk sebelumnya pada area tumpang tindih.")
    shape_defaults = [
        (True, "Lingkaran 1", "Lingkaran", 0.0, 0.0, 1.1, 1.1, 0.55),
        (True, "Elips 2", "Elips", 0.18, 0.05, 0.42, 0.26, 1.15),
        (False, "Persegi 3", "Persegi panjang", -0.4, -0.35, 0.3, 0.5, 0.8),
        (False, "Lingkaran 4", "Lingkaran", 0.45, 0.4, 0.25, 0.25, 1.5),
    ]
    for ix, defaults in enumerate(shape_defaults, start=1):
        active0, name0, kind0, cx0, cy0, width0, height0, mu0 = defaults
        with st.sidebar.expander(f"Bentuk {ix}", expanded=(ix <= 2)):
            active = st.checkbox("Aktifkan bentuk", value=active0, key=f"active_{ix}")
            name = st.text_input("Nama", value=name0, key=f"name_{ix}")
            kind = st.selectbox("Jenis bentuk", ["Lingkaran", "Elips", "Persegi panjang"],
                                index=["Lingkaran", "Elips", "Persegi panjang"].index(kind0), key=f"kind_{ix}")
            cx = st.slider("Pusat x", -1.0, 1.0, float(cx0), 0.05, key=f"cx_{ix}")
            cy = st.slider("Pusat y", -1.0, 1.0, float(cy0), 0.05, key=f"cy_{ix}")
            width = st.slider("Lebar/diameter", 0.05, 2.0, float(width0), 0.05, key=f"width_{ix}")
            height = st.slider("Tinggi", 0.05, 2.0, float(height0), 0.05, key=f"height_{ix}")
            mu = st.slider("Koefisien atenuasi μ", 0.0, 3.0, float(mu0), 0.05, key=f"mu_{ix}")
            if active:
                shapes.append({"name": name.strip() or "Bentuk", "kind": kind,
                               "cx": float(cx), "cy": float(cy), "width": float(width),
                               "height": float(width if kind == "Lingkaran" else height), "mu": float(mu)})
else:
    uploaded_file = st.sidebar.file_uploader("Pilih citra", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    upload_scale = st.sidebar.slider("Skala atenuasi citra", 0.1, 3.0, 1.2, 0.1)
    invert_image = st.sidebar.checkbox("Balik grayscale (gelap = atenuasi tinggi)", value=False)

with st.sidebar.expander("Translasi dan rotasi", expanded=True):
    beam_angle = st.slider("Arah sinar awal β₀ (°)", 0, 179, 0, 1)
    translation_angle = st.slider("Sudut translasi relatif terhadap sinar (°)", 45, 135, 90, 1)
    rotation_start = st.slider("Rotasi awal (°)", 0, 359, 0, 1)
    rotation_end = st.slider("Rotasi akhir (°)", 1, 360, 180, 1)
    rotation_step = st.slider("Langkah rotasi (°)", 1, 15, 2, 1)
    translation_count = st.slider("Jumlah posisi translasi", 16, 400, 128, 1)

with st.sidebar.expander("Sumber dan detektor", expanded=True):
    intensity_0 = st.slider("Intensitas awal I₀", 1000, 100000, 20000, 1000)
    add_noise = st.checkbox("Aktifkan derau hitungan foton (Poisson)", value=False)
    noise_seed = st.number_input("Seed derau", min_value=0, max_value=1000000, value=42, step=1)

with st.sidebar.expander("Rekonstruksi", expanded=True):
    method = st.selectbox("Metode rekonstruksi", ["FBP", "SART"], format_func=lambda x: "Filtered Back Projection (FBP)" if x == "FBP" else "SART iteratif")
    sart_iterations = st.slider("Iterasi SART", 1, 10, 3, 1)

run = st.sidebar.button("Jalankan simulasi", type="primary", use_container_width=True)

if run:
    try:
        if source_mode == "Bentuk geometris":
            object_mu = make_object(int(n), shapes, background_mu)
            object_label = f"Objek geometri buatan pengguna ({len(shapes)} bentuk aktif)"
        else:
            object_mu = load_uploaded_object(uploaded_file, int(n), upload_scale, invert_image)
            object_label = "Citra grayscale yang diunggah"

        if intensity_0 <= 0:
            raise ValueError("Intensitas awal I₀ harus lebih besar dari nol.")
        result = simulate_tomography(
            object_mu=object_mu,
            beam_angle_initial=beam_angle,
            translation_relative_angle=translation_angle,
            rotation_start=rotation_start,
            rotation_end=rotation_end,
            rotation_step=rotation_step,
            n_translations=translation_count,
            intensity_0=intensity_0,
            add_noise=add_noise,
            noise_seed=int(noise_seed),
            reconstruction_method=method,
            sart_iterations=sart_iterations,
        )
        st.session_state["tomo_result"] = result
        st.session_state["tomo_meta"] = {
            "object_label": object_label,
            "beam_angle": beam_angle,
            "translation_angle": translation_angle,
            "intensity_0": intensity_0,
            "add_noise": add_noise,
            "method": method,
        }
    except Exception as exc:
        st.error(f"Simulasi belum dapat dijalankan: {exc}")
        st.info("Periksa file citra, rentang rotasi, dan parameter yang dipilih.")

if "tomo_result" not in st.session_state:
    st.info("Atur parameter pada panel kiri, lalu tekan **Jalankan simulasi**.")
    st.markdown("**Petunjuk:** objek dapat dibentuk dari hingga empat geometri atau dari citra grayscale. Hasil mencakup lintasan sinar, intensitas detektor, sinogram, rekonstruksi, RMSE, dan unduhan CSV.")
else:
    result = st.session_state["tomo_result"]
    meta = st.session_state["tomo_meta"]
    st.success(f"Simulasi selesai: {meta['object_label']}")
    st.write(f"Arah sinar awal: **{meta['beam_angle']}°** · Sudut translasi relatif: **{meta['translation_angle']}°** · Intensitas awal: **{meta['intensity_0']:,}**")
    if meta["translation_angle"] != 90:
        st.warning("Sudut translasi bukan 90°. Rentang offset terukur menyempit dan artefak rekonstruksi dapat bertambah.")
    c1, c2 = st.columns(2)
    with c1:
        angle_fraction = st.slider("Sudut terpilih (fraksi)", 0.0, 1.0, 0.0, 0.05)
    with c2:
        translation_fraction = st.slider("Translasi terpilih (fraksi)", 0.0, 1.0, 0.5, 0.05)
    render_results(result, angle_fraction, translation_fraction,
                   method=meta["method"], add_noise=meta["add_noise"])

with st.expander("Asumsi dan batasan model"):
    st.markdown("""
    - Objek dianggap dua dimensi dan berkas diasumsikan paralel.
    - Intensitas transmisi dihitung dengan model Beer–Lambert: `I = I₀ exp(-∫ μ dl)`.
    - Derau Poisson merupakan model sederhana untuk variasi hitungan foton.
    - Model belum memasukkan hamburan, berkas polikromatik, kalibrasi perangkat, atau geometri CT medis nyata.
    - Simulator ini untuk pembelajaran komputasi tomografi, bukan untuk diagnosis medis.
    """)
