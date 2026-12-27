# Revisi_Kapsel_Komputasi_Kel3

# Deteksi Alat Pelindung Diri (APD) dengan Faster R-CNN: Revisi Eksperimen E–H

Revisi tugas akhir mata kuliah Kapita Selekta Sains Komputasi, Kelompok 3, Departemen Matematika, Institut Teknologi Sepuluh Nopember.

Repo ini berisi empat eksperimen lanjutan (E, F, G, H) untuk model **Faster R-CNN ResNet50-FPN v2** pada dataset **Construction-PPE** (12 kelas). Keempatnya dikembangkan dari Eksperimen D untuk menangani dua masalah: **jumlah data tiap kelas yang tidak seimbang** dan **overfitting**.

**Model akhir adalah Eksperimen H**, dengan mAP50-95 sebesar **0,5998** pada data validasi dan **0,587** pada data uji.

Eksperimen awal (A–D) ada di repo sebelumnya: [liaafa/tugaseaskapsel](https://github.com/liaafa/tugaseaskapsel).

## Isi eksperimen

| Eksperimen | Nama run | Perubahan | Notebook |
|---|---|---|---|
| E | `expD_bal` | D + oversampling (800 → 1.379 citra) | [Eksperimen E.ipynb](Eksperimen%20E.ipynb) |
| F | `expD_bal3` | D + oversampling lebih kuat (800 → 2.359 citra) + weighted cross-entropy (1/n) + weight decay 0,0005 | [Eksperimen F.ipynb](Eksperimen%20F.ipynb) |
| G | `expD_bal5` | D + weighted cross-entropy (1/√n) + weight decay 0,0005, tanpa oversampling | [Eksperimen G.ipynb](Eksperimen%20G.ipynb) |
| **H** | `expD_bal6` | G + random crop + pelatihan multiskala + label smoothing 0,1 | [Eksperimen H.ipynb](Eksperimen%20H.ipynb) |

Judul di dalam notebook memakai nama versi lama (misalnya "Eksperimen D v6"). Gunakan kolom "Nama run" untuk mencocokkannya.

Pengaturan yang sama di semua eksperimen: bobot awal COCO, 3 lapisan backbone dilatih, SGD (lr 0,005; momentum 0,9), cosine annealing, batch 4, 30 epoch, seed 42, serta augmentasi flip horizontal dan ColorJitter.

## Hasil

Model dipilih **hanya dari mAP50-95 data validasi**. Hasil uji eksperimen lain dicantumkan sebagai pembanding.

| Eksperimen | Val mAP50-95 | Epoch terbaik | Selisih train−val | Uji mAP50-95 | Uji mAP50 | Uji precision | Uji recall | Uji F1 |
|---|---|---|---|---|---|---|---|---|
| D (acuan) | 0,5909 | 10 | 0,089 | 0,568 | 0,804 | 0,939 | 0,782 | 0,854 |
| E | 0,5929 | 27 | 0,183 | 0,571 | 0,793 | 0,934 | 0,796 | 0,860 |
| F | 0,5953 | 24 | 0,175 | 0,569 | 0,783 | 0,938 | 0,779 | 0,851 |
| G | 0,5918 | 22 | 0,170 | 0,579 | 0,809 | 0,932 | 0,800 | **0,861** |
| **H** | **0,5998** | 30 | **0,071** | **0,587** | **0,816** | 0,922 | 0,797 | 0,855 |

Selisih train−val adalah selisih mAP50-95 antara 500 citra latih dan data validasi. Makin kecil, makin ringan overfitting-nya. Ambang skor tiap model dipilih dari data validasi (H: 0,60).

**Ringkasnya**
- Menyeimbangkan kelas saja (E, F, G) hanya menaikkan mAP validasi 0,001–0,004, dan selisih train−val-nya masih 0,170–0,183.
- Setelah ditambah random crop, multiskala, dan label smoothing (H), selisih train−val turun menjadi 0,071 dan mAP validasi menjadi yang tertinggi.
- Kesalahan utama model H adalah objek yang terlewat (271 dari 1.484 objek uji), bukan salah kelas (30 objek).

![Loss Eksperimen G dan H](gambar/loss_G_vs_H.png)

<details>
<summary>Confusion matrix dan contoh deteksi model H</summary>

![Confusion matrix model H](gambar/confusion_matrix_H.png)

Hijau = ground truth, merah = prediksi dengan skor ≥ 0,60.

![Contoh hasil deteksi model H](gambar/contoh_deteksi_H.jpg)

</details>

## Struktur repo

```
├── Eksperimen E.ipynb          notebook beserta hasil run
├── Eksperimen F.ipynb
├── Eksperimen G.ipynb
├── Eksperimen H.ipynb          model akhir
├── confusion_matrix.py         membuat confusion matrix H dari CSV
├── splits/                     daftar berkas latih, validasi, dan uji
├── hasil/                      log, ground truth, dan prediksi data uji model H
└── gambar/                     gambar untuk README
```

## Dataset

Dataset: [Construction-PPE dari Ultralytics](https://docs.ultralytics.com/datasets/detect/construction-ppe/), lisensi CC BY 4.0.

| Bagian | Jumlah citra | Asal |
|---|---|---|
| Latih | 800 | Data latih bawaan |
| Validasi | 100 | Setengah data validasi bawaan (diacak, seed 42) |
| Uji | 100 | Setengah lainnya |

Dataset tidak disertakan di repo ini, tetapi salinannya bisa diunduh dari [Google Drive](https://drive.google.com/file/d/1ewIMv7gt138WxG8OfTNBPZ46bSMwyTFn/view). Setelah diekstrak, susunannya harus seperti ini:

```
construction-ppe/
├── images/train/   images/val/
└── labels/train/   labels/val/
```

## Cara menjalankan

**Eksperimen H (Kaggle)**
1. Buat notebook baru dari `Eksperimen H.ipynb`, lalu tambahkan dataset Construction-PPE lewat **Add Input**.
2. Aktifkan **GPU** dan **Internet** (untuk mengunduh bobot COCO).
3. Jalankan semua sel secara berurutan. Hasilnya tersimpan di `/kaggle/working/ckpt`.

**Eksperimen E, F, dan G (komputer lokal dengan GPU NVIDIA)**
1. Pasang PyTorch dan torchvision versi CUDA sesuai [petunjuk resmi](https://pytorch.org/get-started/locally/), lalu:
   ```bash
   pip install torchmetrics pycocotools pandas matplotlib pyyaml pillow ipykernel
   ```
2. Sesuaikan `DATA_DIR` (folder dataset) dan `CKPT_DIR` (folder hasil) di awal notebook.
3. Jalankan semua sel secara berurutan. Kalau terhenti di tengah, jalankan ulang; pelatihan dilanjutkan dari checkpoint terakhir.

**Confusion matrix model H (tanpa GPU dan tanpa melatih ulang)**
```bash
pip install torch torchvision pandas matplotlib
python confusion_matrix.py
```

| Eksperimen | GPU | Waktu per epoch |
|---|---|---|
| F | NVIDIA RTX 4090 | ± 6,4 menit |
| G | NVIDIA RTX 4090 | ± 2,8 menit |
| H | NVIDIA Tesla T4 (Kaggle) | ± 11,5 menit |

Model H berisi 43,31 juta parameter (173,6 MB). Latensinya sekitar 267 ms per citra (3,8 FPS) di Tesla T4.

## Bobot model

Bobot dan berkas hasil lengkap ada di [folder Revisi di Google Drive](https://drive.google.com/drive/folders/1JyO1lM7AZ3fxlAXs64qX66C5vrkRfbbM):

| Eksperimen | Folder | Bobot terbaik |
|---|---|---|
| E | [Eksperimen E](https://drive.google.com/drive/folders/1BAFUKxww9VfrA3XS8y_w1jqqCDZbJhfc) | `expD_bal.pt` |
| F | [Eksperimen F](https://drive.google.com/drive/folders/1U7WMEbCp9NRkicv9yEa13c9SjBDT410E) | `expD_bal3.pt` |
| G | [Eksperimen G](https://drive.google.com/drive/folders/1F7lRr6pjE96QFybVKgAQWa24ogwSfbau) | `expD_bal5.pt` |
| **H** | [Eksperimen H](https://drive.google.com/drive/folders/17LIBOPRwPhAoKcDifTto2GGh-f4VRkIr) | `expH.pt` |

Notebook H memakai nama `expD_bal6.pt`, jadi ganti nama `expH.pt` menjadi `expD_bal6.pt` sebelum memuatnya dari notebook.

## Keterbatasan

- Setiap eksperimen baru dijalankan dengan satu seed dan data ujinya hanya 100 citra, jadi selisih kecil antar-eksperimen belum tentu signifikan.
- F, G, dan H mengubah beberapa hal sekaligus, sehingga pengaruh tiap komponen belum bisa dipisahkan.
- Objek kecil masih sering terlewat (AP small 0,160; AP large 0,746), dan kelas tersulit tetap `no_goggle` (AP50-95 0,233).

## Anggota Kelompok 3

- Femita Pamudyawati
- Amalia Firdausi
- Ariska Nurdyanti

## Penggunaan alat bantu AI

Claude (Anthropic) digunakan untuk membantu menyusun dan memperbaiki kode notebook, memberi saran rancangan eksperimen, dan menyusun README ini. Pelatihan model dan pemeriksaan hasil dilakukan oleh anggota kelompok.
