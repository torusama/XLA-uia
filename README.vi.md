<h1 align="center">BoneScope</h1>

<h3 align="center">Phân vùng u xương và so sánh mô hình trên ảnh X-quang</h3>

<p align="center">
  Xem dự đoán của ViT-Detail, ViT Linear và EfficientViT cạnh mask ground truth trên BTXRD.
</p>

<p align="center">
  <a href="README.md"><img alt="English" src="material/readme-language-en.svg"></a>
  <a href="README.vi.md"><img alt="Tiếng Việt" src="material/readme-language-vi.svg"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&amp;logoColor=black">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-003B57?logo=sqlite&amp;logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&amp;logoColor=white">
</p>

<p align="center"><strong>Seminar Xử lý ảnh · Phân vùng u xương trên BTXRD</strong></p>

---

## Tổng quan

BoneScope là project seminar so sánh **ViT-Detail**, **ViT Linear** và **EfficientViT-Seg-B1** trên bài toán phân vùng nhị phân u xương. Mỗi mô hình dự đoán mask từ ảnh X-quang 224 × 224. Repo gồm mã huấn luyện, notebook Kaggle và demo chạy trên trình duyệt.

## Tính năng

- Duyệt 561 ảnh test, xem ground truth và dự đoán của từng mô hình.
- So sánh Dice, IoU, độ trễ, throughput, RAM, CPU, VRAM, số tham số và GFLOPs trên cùng ảnh.
- Chạy cả ba mô hình theo lô trên cùng 560 ảnh test đã kiểm tra, theo dõi tiến độ và dừng sau ảnh hiện tại.
- Khi lượt chạy hoàn tất, xem biểu đồ tổng hợp và tải ZIP gồm biểu đồ PNG, CSV từng ảnh, số liệu tổng hợp và danh sách ảnh đã lọc.
- Lọc lịch sử theo phiên hoặc lượt chạy, mở rộng biểu đồ và xuất CSV. Lịch sử lưu trong `outputs/demo_history.sqlite3`.

## Minh họa

Mỗi cặp gồm ảnh X-quang, ground truth và mask dự đoán của ba mô hình, đặt cạnh các chỉ số tương ứng.

| Ví dụ 1 · Phân vùng | Ví dụ 1 · Chỉ số |
| :---: | :---: |
| ![Ảnh X-quang, ground truth và dự đoán của ba mô hình ở ví dụ thứ nhất](material/1a.png) | ![Dice, IoU và các chỉ số suy luận ở ví dụ thứ nhất](material/1b.png) |

| Ví dụ 2 · Phân vùng | Ví dụ 2 · Chỉ số |
| :---: | :---: |
| ![Ảnh X-quang, ground truth và dự đoán của ba mô hình ở ví dụ thứ hai](material/2a.png) | ![Dice, IoU và các chỉ số suy luận ở ví dụ thứ hai](material/2b.png) |

| Lịch sử suy luận · 20 giây | So sánh mô hình · 21 giây |
| :---: | :---: |
| ![Xem lịch sử suy luận và các chỉ số](material/vid-01-loop.webp) | ![So sánh mask của các mô hình trên từng ảnh X-quang](material/vid-02-loop.webp) |

## Kiến trúc

### Pipeline dữ liệu và suy luận

```mermaid
flowchart LR
    A["Ảnh X-quang BTXRD + polygon"] --> B["RGB 224×224 + mask ground truth"]
    B --> C["Chuẩn hóa ImageNet"]
    C --> D["ViT-Detail / ViT Linear / EfficientViT"]
    D --> E["Logit 224×224 → sigmoid → ngưỡng 0,5"]
    B --> F["So sánh mask dự đoán với ground truth"]
    E --> F
    F --> G["Mask, chỉ số và lịch sử SQLite"]
```

Loader chuyển ảnh X-quang sang RGB và tô tất cả polygon annotation vào một mask nhị phân; ảnh bình thường có mask rỗng. Loader huấn luyện kiểm tra kích thước ảnh gốc và annotation là 224 × 224. Demo chuẩn hóa cả ba model theo ImageNet với mean `(0.485, 0.456, 0.406)` và độ lệch chuẩn `(0.229, 0.224, 0.225)`. Mỗi model trả một logit foreground cho mỗi pixel ở kích thước 224 × 224; sigmoid và ngưỡng mặc định 0,5 tạo mask dự đoán.

Với mỗi ảnh, backend đối chiếu các pixel dự đoán với ground truth để tính TP, FP, FN và TN. Dice là `2TP / (2TP + FP + FN)`, IoU là `TP / (TP + FP + FN)`; khi cả hai mask đều rỗng, hai điểm được quy ước bằng 1. Backend gửi lớp phủ màu và chỉ số lên web, đồng thời lưu lịch sử suy luận vào SQLite. Demo cục bộ chạy một lượt forward; kết quả test Kaggle bên dưới dùng thêm TTA lật ngang.

### ViT-B/16 với linear decoder

```mermaid
flowchart LR
    I["RGB 224×224"] --> P["Patch 16×16"] --> V["Encoder ViT-B/16"]
    V --> T["196 patch token × 768"] --> L["Linear dùng chung 768→1"]
    L --> R["Logit 14×14"] --> U["Nội suy bilinear"] --> O["Logit 224×224"]
```

Encoder pretrained ImageNet thêm CLS token và embedding vị trí, rồi đưa chuỗi qua 12 block Transformer. Đầu ra CLS được bỏ. Một lớp tuyến tính dùng chung ánh xạ mỗi patch token từ 768 đặc trưng thành một logit foreground: `768` trọng số và `1` bias, tổng **769 tham số decoder**. 196 logit được đưa về lưới 14 × 14 rồi nội suy; decoder này không có nhánh CNN skip. Mã nguồn nằm ở `src/xla/models/vit_linear.py`.

### ViT-B/16 với kết nối tắt tích chập

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
---
flowchart LR
    I["X-quang RGB"] --> P["Patch 16×16"] --> V["Encoder ViT"] --> D["Ghép đặc trưng"]
    I --> S["Nhánh conv"] --> D
    D --> H["Đầu mask"] --> O["Mask 224×224"]
```

| Bước | Xử lý |
| --- | --- |
| Tạo patch và mã hóa | Tạo 196 token patch, mỗi token có 768 chiều. Thêm CLS và embedding vị trí, rồi chạy 12 khối Transformer với 12 head. |
| Chiếu ngữ cảnh | Bỏ CLS, đưa token về lưới 14×14 rồi dùng tích chập 1×1 để còn 128 kênh. |
| Nhánh conv | Trích đặc trưng trực tiếp từ ảnh bằng tích chập stride 2, lần lượt tạo tensor 112×112×24, 56×56×48 và 28×28×64. |
| Ghép đặc trưng | Nội suy bilinear rồi nối kênh ở ba mức. Đầu ra lần lượt là 28×28×96, 56×56×64 và 112×112×32. Mỗi khối ghép dùng conv 3×3, GroupNorm và GELU. |
| Đầu mask | Tích chập 1×1 tạo logit 112×112×1 rồi nội suy bilinear về kích thước ảnh. |

Mã nguồn nằm ở `src/xla/models/vit_detail.py`.

### EfficientViT-Seg-B1

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    htmlLabels: false
---
flowchart LR
    I["X-quang RGB"] --> B["Backbone B1"] --> P["Stage 2–4"]
    P --> F["Cộng đặc trưng"] --> H["Đầu mask"] --> O["Mask 224×224"]
```

| Bước | Xử lý |
| --- | --- |
| Stem và stage 1 | Trích đặc trưng 112×112×16 rồi giảm xuống 56×56×32. |
| Stage 2–4 | Tạo đầu ra 28×28×64, 14×14×128 và 7×7×256. Stage 2 có ba MBConv. Stage 3 và 4 mở đầu bằng MBConv giảm kích thước, sau đó có lần lượt ba và bốn khối EfficientViT kết hợp LiteMLA với MBConv. |
| Cộng đặc trưng | Chiếu cả ba đầu ra về 64 kênh bằng conv 1×1, nội suy theo hệ số 1×, 2×, 4× rồi cộng ở kích thước 28×28. |
| Đầu mask | Ba khối MBConv có nối tắt và conv 1×1 tạo logit 28×28×1, sau đó nội suy bilinear về kích thước ảnh. |

Adapter của demo nằm ở `demo/backend/models.py`. Revision EfficientViT được ghi trong `docs/sources.md`.

### Quy trình huấn luyện và đánh giá

Ba lượt train Kaggle dùng cùng dữ liệu đã lọc: **1.302 ảnh train có u**, 562 ảnh validation và 561 ảnh test. Loader train lật ngang với xác suất 0,5 và xoay tối đa ±15° với xác suất 0,5, áp dụng cùng phép biến đổi cho ảnh và mask. Validation và test không dùng augmentation ngẫu nhiên.

| Cấu hình | ViT-Detail và ViT Linear | EfficientViT-Seg-B1 |
| --- | --- | --- |
| Khởi tạo | Encoder torchvision ViT-B/16 pretrained ImageNet-1K | Backbone timm EfficientViT-B1 pretrained ImageNet-1K |
| Optimizer | AdamW: backbone `2e-5`, decoder `2e-4` | AdamW: toàn model `2e-4` |
| Cấu hình chung | 50 epoch, batch 8, seed 42, weight decay `0,01`; cosine schedule về `1e-6` | Giống hai model ViT |
| Loss | BCE với trọng số foreground 10 cộng soft Dice gộp batch, smoothing 1 | Giống hai model ViT |

Chọn checkpoint có **Dice foreground gộp pixel trên validation** cao nhất ở ngưỡng 0,5; tập test không tham gia chọn checkpoint. ViT-Detail được chọn ở epoch 32 và ViT Linear ở epoch 30. Khi chấm test Kaggle, model lấy trung bình xác suất từ ảnh gốc và ảnh lật ngang sau khi lật đầu ra về chiều gốc, rồi lấy ngưỡng 0,5. Demo web không dùng TTA, nên số đo demo và kết quả Kaggle không cùng quy trình suy luận. Cấu hình đầy đủ nằm trong `docs/experiments.md` và các notebook tại `notebooks/`.

### Cây thư mục

```text
start-web.ps1      Launcher Windows
requirements.txt   Thư viện Python cho demo và huấn luyện
demo/              Giao diện, HTTP API và SQLite
src/xla/           Loader, mô hình, vòng lặp train và mã Segmenter
scripts/           Chuẩn bị dữ liệu, train và đóng gói notebook
notebooks/         Job và metadata Kaggle
configs/           Cấu hình mô hình, dataset và thí nghiệm
data/              Dataset và manifest cục bộ
outputs/           Checkpoint, kết quả Kaggle và lịch sử demo
docs/              Dữ liệu, thí nghiệm và nguồn
material/          Ảnh chụp và video demo
paper/             Bài báo tham khảo
tests/             Kiểm thử Python
```

## Chạy nhanh

Cần Python 3.10 trở lên. Từ thư mục project, chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\start-web.ps1
```

Mở `http://127.0.0.1:8765` khi terminal báo server sẵn sàng. Chọn **So sánh** để xem mask của ba model trên cùng ảnh hoặc chạy cả tập test đã lọc. Nhấn **Ctrl+C** để dừng server. Thêm `-Port 8766` nếu cổng mặc định đang bận.

Launcher tải archive BTXRD, danh sách ảnh test và hai checkpoint public, tổng khoảng 410 MB. Script kiểm tra SHA-256 và dùng lại file ở các lần sau. Lần đầu tải ViT Linear (327 MiB) cần Kaggle CLI đã đăng nhập; checkpoint được tải từ phiên bản 1 của notebook public. Nếu đã có checkpoint, đặt file ở đường dẫn trong bảng hoặc dùng `XLA_VIT_LINEAR_CHECKPOINT` để chỉ tới file.

| Gói public trên Kaggle | Nội dung |
| --- | --- |
| `vtan2405/bonescope-btxrd-splits` | Archive ảnh và annotation, manifest train/validation/test, danh sách 1.302 ảnh train có u dùng cho cả ba model |
| `vtan2405/bonescope-btxrd-checkpoints` | Trọng số ViT-Detail và EfficientViT |

| Mô hình trong demo | Checkpoint mặc định |
| --- | --- |
| ViT-B/16 có skip tích chập | `outputs/kaggle_checks/vit-detail/best_vit_detail.pt` · epoch 32 · ngưỡng 0,5 |
| ViT-B/16 + Linear decoder | `outputs/kaggle_checks/vit-linear/best_vit_linear.pt` · epoch 30 · ngưỡng 0,5 |
| EfficientViT-Seg-B1 | `outputs/kaggle_checks/efficientvit/best_evit_seg_btxrd.pth` · ngưỡng 0,5 |

Archive lưu ở `data/raw/` và danh sách ảnh test lưu ở `data/splits/`. Git bỏ qua trọng số, dữ liệu đã tải và kết quả sinh ra khi chạy. Để dùng checkpoint khác, đặt `XLA_VIT_DETAIL_CHECKPOINT`, `XLA_VIT_LINEAR_CHECKPOINT` hoặc `XLA_EFFICIENTVIT_CHECKPOINT`.

## Đánh giá

### Dữ liệu

Phiên bản 2 trên Kaggle lưu nguyên archive `btxrd_final.zip` dưới tên `btxrd_final.bin` để giữ checksum. Launcher lưu lại với đuôi `.zip` trên máy. Archive lấy từ revision `cf8b0569b18e43e7cecab412a06e60aeaf258b32` trên Hugging Face. Manifest loại ảnh trùng byte có nhãn xung đột và ảnh train trùng với tập giữ lại. Yao và cộng sự phát hành BTXRD theo CC BY 4.0. Nguồn dữ liệu và quy trình tái tạo split nằm trong `docs/btxrd_data.md`.

| Tập sau lọc | Bình thường | Có u | Tổng |
| --- | ---: | ---: | ---: |
| Train | 1.311 | 1.302 | 2.613 |
| Validation | 282 | 280 | 562 |
| Test | 281 | 280 | 561 |

### Kết quả Kaggle

Cả ba model train trên cùng **1.302 ảnh có u**. Checkpoint được chọn trên 562 ảnh validation rồi chấm trên cùng **561 ảnh test** với ngưỡng 0,5 và TTA lật ngang.

| Mô hình | Dice pixel gộp | IoU pixel gộp | Dice TB ảnh có u | Ảnh thường tô nhầm dưới 25 pixel | Tham số (triệu) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ViT-Detail | 70,51% | 54,45% | 52,80% | 59,07% | 86,21 |
| ViT Linear | 71,29% | 55,39% | 49,58% | 63,35% | 85,80 |
| EfficientViT-Seg-B1 | **74,04%** | **58,78%** | **57,09%** | **69,04%** | **4,78** |

ViT Linear hơn ViT-Detail **0,78 điểm phần trăm** Dice gộp pixel. ViT-Detail hơn ViT Linear **3,21 điểm** Dice trung bình khi mỗi ảnh có u được tính ngang nhau. EfficientViT dẫn đầu cả bốn chỉ số phân vùng trong bảng.

Lượt chạy ViT Mask Transformer trước đây đạt 62,38% Dice và 45,33% IoU gộp pixel trên validation ở ngưỡng 0,7.

### Số đo trên web cục bộ

Demo dùng một lượt forward mỗi mô hình trên mỗi ảnh. Dice/IoU trên ảnh đang xem là số đo từng ảnh. Khi mask dự đoán và ground truth cùng rỗng, cả hai chỉ số bằng 1. Báo cáo theo lô có thêm Dice/IoU pixel gộp và tính ảnh bình thường là tô nhầm khi có ít nhất một pixel foreground dự đoán. Độ trễ đo lượt forward, RAM lấy theo RSS tiến trình, VRAM dựa trên vùng tensor PyTorch cấp phát và GFLOPs dựa trên các toán tử bộ đếm PyTorch hỗ trợ.

Trước khi chạy theo lô, backend kiểm tra ảnh đọc được, đúng kích thước và SHA-256, khớp annotation và mask, rồi bỏ ảnh trùng byte. Biểu đồ bên dưới lấy từ lượt chạy trên CPU với đủ **560 ảnh đã kiểm tra** (279 ảnh có u và 281 ảnh bình thường). Web và ZIP dùng chung biểu đồ Matplotlib.

<details>
<summary><strong>Chất lượng phân vùng</strong> · độ khớp mask, tô nhầm và Dice từng ảnh</summary>

![Dice, IoU gộp pixel và tỷ lệ tô nhầm trên ảnh bình thường của ba mô hình](material/accuracy.png)

![Precision, recall và độ chính xác pixel của ba mô hình](material/precision-recall.png)

![Biểu đồ Dice trên từng ảnh có u cho ba cặp mô hình](material/paired-dice.png)

</details>

<details>
<summary><strong>Hiệu năng suy luận</strong> · tốc độ, tài nguyên và kích thước mô hình</summary>

![Độ trễ, độ trễ p95 và số ảnh mỗi giây của ba mô hình](material/latency.png)

![Mức sử dụng RAM và CPU của ba mô hình](material/resources.png)

![Số tham số và GFLOPs mỗi lượt suy luận của ba mô hình](material/complexity.png)

</details>

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| `docs/btxrd_data.md` | Revision, lọc ảnh trùng và tái tạo split |
| `docs/experiments.md` | Cấu hình train, Kaggle Output và các lượt chạy trước đây |
| `docs/sources.md` | Bài báo, mô hình và giấy phép đi kèm |

### Phát triển

Sau khi có môi trường Python, cài package dự án ở chế độ editable để chạy CLI và test:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m xla doctor
.\.venv\Scripts\python.exe -m pytest -q
```

Để tạo bản demo tĩnh chứa ảnh và ground truth từ dữ liệu đã có, chạy `python -m demo.build_site`.
