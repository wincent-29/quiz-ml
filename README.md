# Quiz MLOps: 4 Model, 4 Dataset

| Folder | Dataset | Model | Image Docker | Port |
|---|---|---|---|---|
| `1_breast_cancer_random_forest` | Breast Cancer (30 fitur) | Random Forest | `cancer-api` | 8001 |
| `2_wine_logistic_regression` | Wine (13 fitur) | Logistic Regression | `wine-api` | 8002 |
| `3_fashion_mnist_cnn` | Fashion-MNIST (gambar 28x28) | CNN PyTorch | `fashion-api` | 8003 |
| `4_digits_knn` | Digits (gambar 8x8 = 64 fitur) | KNN | `digits-api` | 8004 |

Satu orang pegang satu folder. Tiap folder berdiri sendiri.

| Soal | Dikerjakan di |
|---|---|
| 1. 4 model, 4 dataset | empat folder di atas |
| 2. MLflow + W&B, minimal 2 sweep per model | `train.ipynb`: fungsi `train()`, **Sweep 1 (grid)** dan **Sweep 2 (random)** |
| 3. Containerize per model | `app.py`, `requirements.txt`, `Dockerfile` di tiap folder |
| 4. Deploy ke komputer lab lain | Langkah 4 dan 5 di bawah |

Tiap sweep run dicatat dua kali: ke W&B (`wandb.log`) dan ke MLflow (`mlflow.start_run`, nama run-nya sama dengan nama run W&B). Model terbaik dari kedua sweep yang disimpan dan di-upload.

Model hasil training sudah ikut di repo, jadi Docker bisa langsung di-build walaupun notebook belum dijalankan. **Notebook tetap harus dijalankan** supaya tracking MLflow dan W&B muncul di akun masing-masing.

Contoh di bawah memakai folder 1. Untuk folder lain, ganti nama folder, image, dan port sesuai tabel. Semua perintah untuk **PowerShell**.

---

## Langkah 1: ambil repo dan siapkan Python

```powershell
git clone <url-repo>
cd quiz-ml
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install notebook
```

Kalau `Activate.ps1` ditolak, pakai Command Prompt dan jalankan `venv\Scripts\activate.bat`.

## Langkah 2: jalankan notebook (training + tracking)

```powershell
cd 1_breast_cancer_random_forest
jupyter notebook train.ipynb
```

Jalankan cell dari atas ke bawah. Saat `wandb.login()`, paste API key dari https://wandb.ai/authorize. **Jangan tulis API key di kode.**

Di VS Code juga bisa: buka `train.ipynb`, lalu pilih kernel `venv`.

**Lihat W&B:** klik link sweep yang muncul setelah `wandb.sweep`. Di halaman sweep, lihat grafik **Parallel coordinates** untuk membandingkan kombinasi parameter.

**Lihat MLflow:** buka terminal baru di folder repo:

```powershell
.\venv\Scripts\Activate.ps1
cd 1_breast_cancer_random_forest
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri ./mlruns
```

Lalu buka http://localhost:5000.

## Langkah 3: containerize

Pastikan Docker Desktop sudah menyala. Di dalam folder `1_breast_cancer_random_forest`:

```powershell
docker build -t cancer-api .
docker run -d --name cancer-api -p 8001:8000 cancer-api
docker ps
```

Tes: buka http://localhost:8001/docs, pilih `POST /predict`, **Try it out**, lalu **Execute**.

| Folder | Input contoh | Hasil |
|---|---|---|
| 1 | `{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}` | `malignant` |
| 2 | `{"features": [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]}` | `class_0` |
| 3 | upload `contoh_sneaker.png` | `Sneaker` |
| 4 | `{"features": [0, 0, 5, 13, 9, 1, 0, 0, 0, 0, 13, 15, 10, 15, 5, 0, 0, 3, 15, 2, 0, 11, 8, 0, 0, 4, 12, 0, 0, 8, 8, 0, 0, 5, 8, 0, 0, 9, 8, 0, 0, 4, 11, 0, 1, 12, 7, 0, 0, 2, 14, 5, 10, 12, 0, 0, 0, 0, 6, 13, 10, 0, 0, 0]}` | `0` |

Contoh input juga sudah terisi otomatis di halaman `/docs`.

## Langkah 4: zip dan taruh di FTP shared

`docker save` membungkus image jadi satu file, sehingga teman tidak perlu build atau download library lagi.

```powershell
docker save -o cancer-api.tar cancer-api
Compress-Archive -Path cancer-api.tar -DestinationPath cancer-api.zip
```

Salin `cancer-api.zip` ke folder FTP shared. Image folder 3 jauh lebih besar karena berisi PyTorch. Kalau `Compress-Archive` gagal karena file lebih dari 2 GB, zip lewat klik kanan di File Explorer atau 7-Zip.

## Langkah 5: deploy di komputer teman

Teman menyalin zip dari FTP, lalu menjalankan:

```powershell
Expand-Archive cancer-api.zip -DestinationPath cancer-api
docker load -i cancer-api\cancer-api.tar
docker run -d --name cancer-api -p 8001:8000 cancer-api
```

Buka http://localhost:8001/docs di komputer teman. Port tiap model berbeda, jadi keempatnya bisa hidup bersamaan di satu komputer.

---

## Kalau error

| Error | Solusi |
|---|---|
| `error during connect` / `docker daemon is not running` | Nyalakan Docker Desktop, tunggu sampai siap |
| `container name "/cancer-api" is already in use` | `docker rm -f cancer-api`, lalu run lagi |
| `port is already allocated` | Ganti angka kiri: `-p 8011:8000` |
| Container langsung mati | `docker logs cancer-api` |
| API 422 | Jumlah atau format input salah |
| Tes API di notebook gagal: port dipakai | Container masih hidup. `docker stop cancer-api` dulu |
| `file store ... maintenance mode` saat `mlflow ui` | `$env:MLFLOW_ALLOW_FILE_STORE="true"` belum dijalankan di terminal itu |
| Grafik sweep kosong / tidak ada run terbaik | Nama metric di `sweep_config` harus sama dengan di `wandb.log` (`test_accuracy`) |
| `NameError: best_model` | Sweep belum dijalankan. Jalankan cell `wandb.agent` dulu |
| Artifact not found | Jalankan dulu cell upload, dan pastikan `PROJECT` tidak diubah di tengah jalan |

## Kalau ditanya dosen

- **Apa itu sweep?** Config (daftar parameter) + fungsi train + agent yang menjalankan train untuk tiap kombinasi. Sweep 1 `grid` mencoba semua kombinasi, Sweep 2 `random` memilih acak dari pilihan yang lebih banyak.
- **Kenapa pakai MLflow dan W&B?** Tugasnya sama, mencatat parameter, metric, dan artifact. Di sini MLflow tersimpan lokal, W&B online.
- **Kenapa versi scikit-learn dikunci?** Model `.joblib` sebaiknya dibuka dengan versi yang sama seperti saat dibuat.
- **Kenapa Wine pakai `StandardScaler`?** Skala fiturnya jauh berbeda. Scaler digabung dengan model, jadi API otomatis melakukan langkah yang sama.
- **Kenapa Digits pakai KNN?** Gambarnya kecil (8x8) dan skala pixel-nya sama (0-16), jadi cukup dibandingkan jaraknya ke tetangga terdekat. Parameter yang di-sweep `n_neighbors` dan `weights`.
- **Kenapa `app.py` CNN menulis ulang class model?** File `.pt` hanya berisi bobot, bukan bentuk modelnya.
- **Kenapa tidak perlu Python di komputer teman?** Python, library, dan model sudah ada di dalam image.
- **Kelemahannya?** Model terbaik dipilih memakai data test, jadi akurasinya sedikit optimis. Idealnya ada data validasi terpisah. Data test Wine juga kecil (54).
