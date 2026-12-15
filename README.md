# Quiz MLOps: 3 Model, 3 Dataset

| Folder | Dataset | Model | Image Docker | Port |
|---|---|---|---|---|
| `1_iris_random_forest` | Iris (4 fitur) | Random Forest | `iris-api` | 8001 |
| `2_wine_logistic_regression` | Wine (13 fitur) | Logistic Regression | `wine-api` | 8002 |
| `3_fashion_mnist_cnn` | Fashion-MNIST (gambar 28x28) | CNN PyTorch | `fashion-api` | 8003 |

Satu orang pegang satu folder. Tiap folder berdiri sendiri.

| Soal | Dikerjakan di |
|---|---|
| 1. 3 model, 3 dataset | tiga folder di atas |
| 2. MLflow | `train.ipynb`, bagian `mlflow.` |
| 3. W&B | `train.ipynb`, bagian `wandb.` dan `run.` |
| 4. Containerize | `app.py`, `requirements.txt`, `Dockerfile` |
| 5. Deploy ke teman + zip FTP | Langkah 4 dan 5 di bawah |

Model hasil training sudah ikut di repo, jadi Docker bisa langsung di-build walaupun notebook belum dijalankan. **Notebook tetap harus dijalankan** supaya tracking MLflow dan W&B muncul di akun masing-masing.

Contoh di bawah memakai folder 1. Untuk folder lain, ganti nama folder, image, dan port sesuai tabel. Semua perintah untuk **PowerShell**.

---

## Langkah 1: ambil repo dan siapkan Python

```powershell
git clone <url-repo>
cd quiz-mlops
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install notebook
```

Kalau `Activate.ps1` ditolak, pakai Command Prompt dan jalankan `venv\Scripts\activate.bat`.

## Langkah 2: jalankan notebook (training + tracking)

```powershell
cd 1_iris_random_forest
jupyter notebook train.ipynb
```

Jalankan cell dari atas ke bawah. Saat `wandb.login()`, paste API key dari https://wandb.ai/authorize. **Jangan tulis API key di kode.**

Di VS Code juga bisa: buka `train.ipynb`, lalu pilih kernel `venv`.

**Lihat W&B:** klik link yang muncul setelah `wandb.init`.

**Lihat MLflow:** buka terminal baru di folder repo:

```powershell
.\venv\Scripts\Activate.ps1
cd 1_iris_random_forest
$env:MLFLOW_ALLOW_FILE_STORE="true"
mlflow ui --backend-store-uri ./mlruns
```

Lalu buka http://localhost:5000.

## Langkah 3: containerize

Pastikan Docker Desktop sudah menyala. Di dalam folder `1_iris_random_forest`:

```powershell
docker build -t iris-api .
docker run -d --name iris-api -p 8001:8000 iris-api
docker ps
```

Tes: buka http://localhost:8001/docs, pilih `POST /predict`, **Try it out**, lalu **Execute**.

| Folder | Input contoh | Hasil |
|---|---|---|
| 1 | `{"features": [5.1, 3.5, 1.4, 0.2]}` | `setosa` |
| 2 | `{"features": [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]}` | `class_0` |
| 3 | upload `contoh_sneaker.png` | `Sneaker` |

## Langkah 4: zip dan taruh di FTP shared

`docker save` membungkus image jadi satu file, sehingga teman tidak perlu build atau download library lagi.

```powershell
docker save -o iris-api.tar iris-api
Compress-Archive -Path iris-api.tar -DestinationPath iris-api.zip
```

Salin `iris-api.zip` ke folder FTP shared. Image folder 3 jauh lebih besar karena berisi PyTorch. Kalau `Compress-Archive` gagal karena file lebih dari 2 GB, zip lewat klik kanan di File Explorer atau 7-Zip.

## Langkah 5: deploy di komputer teman

Teman menyalin zip dari FTP, lalu menjalankan:

```powershell
Expand-Archive iris-api.zip -DestinationPath iris-api
docker load -i iris-api\iris-api.tar
docker run -d --name iris-api -p 8001:8000 iris-api
```

Buka http://localhost:8001/docs di komputer teman. Port tiap model berbeda, jadi ketiganya bisa hidup bersamaan di satu komputer.

---

## Kalau error

| Error | Solusi |
|---|---|
| `error during connect` / `docker daemon is not running` | Nyalakan Docker Desktop, tunggu sampai siap |
| `container name "/iris-api" is already in use` | `docker rm -f iris-api`, lalu run lagi |
| `port is already allocated` | Ganti angka kiri: `-p 8011:8000` |
| Container langsung mati | `docker logs iris-api` |
| API 422 | Jumlah atau format input salah |
| Tes API di notebook gagal: port dipakai | Container masih hidup. `docker stop iris-api` dulu |
| `file store ... maintenance mode` saat `mlflow ui` | `$env:MLFLOW_ALLOW_FILE_STORE="true"` belum dijalankan di terminal itu |
| Artifact not found | Jalankan dulu cell upload, dan pastikan `PROJECT` tidak diubah di tengah jalan |

## Kalau ditanya dosen

- **Kenapa pakai MLflow dan W&B?** Tugasnya sama, mencatat parameter, metric, dan artifact. Di sini MLflow tersimpan lokal, W&B online.
- **Kenapa versi scikit-learn dikunci?** Model `.joblib` sebaiknya dibuka dengan versi yang sama seperti saat dibuat.
- **Kenapa Wine pakai `StandardScaler`?** Skala fiturnya jauh berbeda. Scaler digabung dengan model, jadi API otomatis melakukan langkah yang sama.
- **Kenapa `app.py` CNN menulis ulang class model?** File `.pt` hanya berisi bobot, bukan bentuk modelnya.
- **Kenapa tidak perlu Python di komputer teman?** Python, library, dan model sudah ada di dalam image.
- **Kelemahannya?** Model terbaik dipilih memakai data test, jadi akurasinya sedikit optimis. Idealnya ada data validasi terpisah. Data test Iris dan Wine juga kecil (45 dan 54).
