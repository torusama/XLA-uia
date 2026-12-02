<h1 align="center">BoneScope</h1>

<h3 align="center">Phân vùng u xương và so sánh mô hình trên ảnh X-quang</h3>

<p align="center">
  Xem dự đoán của ViT-Detail, ViT Linear và EfficientViT cạnh mask ground truth trên BTXRD.
</p>

<p align="center">
  <a href="README.md"><img alt="Language: English" src="https://img.shields.io/badge/LANGUAGE-ENGLISH-2563eb?style=for-the-badge"></a>
  <a href="README.vi.md"><img alt="Ngôn ngữ: Tiếng Việt" src="https://img.shields.io/badge/NG%C3%94N%20NG%E1%BB%AE-TI%E1%BA%BENG%20VI%E1%BB%86T-20604a?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&amp;logoColor=black">
  <img alt="SQLite" src="https://img.shields.io/badge/SQLite-003B57?logo=sqlite&amp;logoColor=white">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-147CB3?logo=kaggle&amp;logoColor=white">
</p>

<p align="center"><strong>Seminar Xử lý ảnh · Phân vùng u xương trên BTXRD</strong></p>

<p align="center">
  <a href="#tổng-quan">Tổng quan</a> ·
  <a href="#tính-năng">Tính năng</a> ·
  <a href="#minh-họa">Minh họa</a> ·
  <a href="#kiến-trúc">Kiến trúc</a> ·
  <a href="#chạy-nhanh">Chạy nhanh</a> ·
  <a href="#đánh-giá">Đánh giá</a> ·
  <a href="#tài-liệu">Tài liệu</a>
</p>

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

![Cùng một ảnh BTXRD, ground truth và mask của ViT-Detail, ViT Linear và EfficientViT](material/three-model-comparison.png)

| Phân vùng với ViT-Detail | Phân vùng với EfficientViT |
| --- | --- |
| <a href="material/ViT-seg.png"><img src="material/ViT-seg.png" width="440" alt="Ảnh X-quang gối, mask ground truth và vùng u ViT dự đoán"></a> | <a href="material/EViT-seg.png"><img src="material/EViT-seg.png" width="440" alt="Ảnh X-quang vai, mask ground truth và vùng u EfficientViT dự đoán"></a> |

### Phân vùng qua từng ảnh · 0:16

![Ảnh động lặp lại cảnh ViT và EfficientViT lần lượt phân vùng trên nhiều ảnh X-quang](material/live-segmentation-loop.webp)

[Video MP4 gốc](material/chay-tung-fig-evit-vit.mp4)

### Lịch sử độ trễ và tốc độ xử lý · 0:52

![Ảnh động lặp lại cảnh biểu đồ độ trễ và tốc độ cập nhật qua từng lượt chạy](material/inference-history-loop.webp)

[Video MP4 gốc](material/vid-compare-vit-evit.mp4)

### Biểu đồ minh họa từ lượt chạy ViT-Detail và EfficientViT

| Độ chính xác tổng hợp | Dice trên từng ảnh có u |
| --- | --- |
| <a href="material/accuracy.png"><img src="material/accuracy.png" width="440" alt="Dice và IoU pixel gộp cùng tỷ lệ tô nhầm trên ảnh bình thường"></a> | <a href="material/paired-dice.png"><img src="material/paired-dice.png" width="224" alt="Biểu đồ phân tán Dice của ViT và EfficientViT trên từng ảnh có u"></a> |
| **Độ trễ và tốc độ xử lý** | **Tài nguyên suy luận** |
| <a href="material/latency.png"><img src="material/latency.png" width="440" alt="Phân bố độ trễ, độ trễ p95 và số ảnh xử lý mỗi giây"></a> | <a href="material/resources.png"><img src="material/resources.png" width="440" alt="Mức sử dụng RAM và CPU, lượt đo CPU không có dữ liệu VRAM"></a> |
| **Số tham số và GFLOPs** | **So sánh mask trên cùng ảnh** |
| <a href="material/complexity.png"><img src="material/complexity.png" width="320" alt="Số tham số và GFLOPs mỗi lần suy luận của hai mô hình"></a> | <a href="material/ViT-EViT-compare.png"><img src="material/ViT-EViT-compare.png" width="440" alt="Một ảnh X-quang cùng ground truth và dự đoán của hai mô hình"></a> |

## Kiến trúc

Cả ba mô hình nhận ảnh X-quang RGB 224 × 224 đã chuẩn hóa theo ImageNet. Demo nội suy logit lên 224 × 224, áp sigmoid rồi lấy ngưỡng 0,5 để tạo mask. Backend so mask dự đoán với polygon BTXRD đã raster hóa, gửi lớp phủ và chỉ số lên web, rồi lưu kết quả vào SQLite.

### ViT-B/16 với linear decoder

Encoder tạo lưới patch token 14 × 14. Một lớp tuyến tính dùng chung với 769 tham số tạo logit foreground cho từng token, sau đó nội suy bilinear lên kích thước ảnh. [Mã ViT Linear](src/xla/models/vit_linear.py)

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

[Mã ViT](src/xla/models/vit_detail.py)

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

[Adapter của demo](demo/backend/models.py) · [Mã đầu segmentation tại commit đã ghim](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/efficientvit/models/efficientvit/seg.py)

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

Mở [BoneScope trên máy](http://127.0.0.1:8765) khi terminal báo server sẵn sàng. Chọn **So sánh** để xem mask của ba model trên cùng ảnh hoặc chạy cả tập test đã lọc. Nhấn **Ctrl+C** để dừng server. Thêm `-Port 8766` nếu cổng mặc định đang bận.

Launcher tải archive BTXRD, danh sách ảnh test và hai checkpoint public, tổng khoảng 410 MB. Script kiểm tra SHA-256 và dùng lại file ở các lần sau. Lần đầu tải ViT Linear (327 MiB) cần Kaggle CLI và tài khoản có quyền xem notebook riêng tư. Nếu đã có checkpoint, đặt file ở đường dẫn trong bảng hoặc dùng `XLA_VIT_LINEAR_CHECKPOINT` để chỉ tới file. [Kaggle Output của ViT Linear](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-linear-vs-baselines/output)

| Gói public trên Kaggle | Nội dung |
| --- | --- |
| [Dữ liệu BTXRD và các tập](https://www.kaggle.com/datasets/vtan2405/bonescope-btxrd-splits) | Archive ảnh và annotation, manifest train/validation/test, danh sách 1.302 ảnh train có u dùng cho cả ba model |
| [Checkpoint ViT-Detail và EfficientViT](https://www.kaggle.com/datasets/vtan2405/bonescope-btxrd-checkpoints) | Hai file trọng số PyTorch public |

| Mô hình trong demo | Checkpoint mặc định |
| --- | --- |
| ViT-B/16 có skip tích chập | `outputs/kaggle_checks/vit-detail/best_vit_detail.pt` · epoch 32 · ngưỡng 0,5 |
| ViT-B/16 + Linear decoder | `outputs/kaggle_checks/vit-linear/best_vit_linear.pt` · epoch 30 · ngưỡng 0,5 |
| EfficientViT-Seg-B1 | `outputs/kaggle_checks/efficientvit/best_evit_seg_btxrd.pth` · ngưỡng 0,5 |

Archive lưu ở `data/raw/` và danh sách ảnh test lưu ở `data/splits/`. Git bỏ qua trọng số, dữ liệu đã tải và kết quả sinh ra khi chạy. Để dùng checkpoint khác, đặt `XLA_VIT_DETAIL_CHECKPOINT`, `XLA_VIT_LINEAR_CHECKPOINT` hoặc `XLA_EFFICIENTVIT_CHECKPOINT`.

## Đánh giá

### Dữ liệu

Phiên bản 2 trên Kaggle lưu nguyên archive `btxrd_final.zip` dưới tên `btxrd_final.bin` để giữ checksum. Launcher lưu lại với đuôi `.zip` trên máy. Archive lấy từ revision `cf8b0569b18e43e7cecab412a06e60aeaf258b32` trên Hugging Face. Manifest loại ảnh trùng byte có nhãn xung đột và ảnh train trùng với tập giữ lại. Dữ liệu BTXRD gốc do Yao và cộng sự phát hành theo CC BY 4.0. [Dữ liệu gốc](https://api.figshare.com/v2/articles/27865398) · [Kiểm tra và tái tạo split](docs/btxrd_data.md)

| Tập sau lọc | Bình thường | Có u | Tổng |
| --- | ---: | ---: | ---: |
| Train | 1.311 | 1.302 | 2.613 |
| Validation | 282 | 280 | 562 |
| Test | 281 | 280 | 561 |

### Kết quả Kaggle

Cả ba model train trên cùng **1.302 ảnh có u**. Checkpoint được chọn trên 562 ảnh validation rồi chấm trên cùng **561 ảnh test** với ngưỡng 0,5 và TTA lật ngang.

| Mô hình | Dice pixel gộp | IoU pixel gộp | Dice TB ảnh có u | Ảnh thường tô nhầm dưới 25 pixel | Tham số (triệu) | Kaggle |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| ViT-Detail | 70,51% | 54,45% | 52,80% | 59,07% | 86,21 | [Output](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-detail-vs-efficientvit/output) |
| ViT Linear | 71,29% | 55,39% | 49,58% | 63,35% | 85,80 | [Output](https://www.kaggle.com/code/vtan2405/xla-btxrd-vit-linear-vs-baselines/output) |
| EfficientViT-Seg-B1 | **74,04%** | **58,78%** | **57,09%** | **69,04%** | **4,78** | [Output](https://www.kaggle.com/code/qunthy/efficientvit-seg/output) |

ViT Linear hơn ViT-Detail **0,78 điểm phần trăm** Dice gộp pixel. ViT-Detail hơn ViT Linear **3,21 điểm** Dice trung bình khi mỗi ảnh có u được tính ngang nhau. EfficientViT dẫn đầu cả bốn chỉ số phân vùng trong bảng. [Cấu hình và các lượt chạy Segmenter trước đây](docs/experiments.md)

Lượt chạy ViT Mask Transformer trước đây đạt 62,38% Dice và 45,33% IoU gộp pixel trên validation ở ngưỡng 0,7.

### Số đo trên web cục bộ

Demo dùng một lượt forward mỗi mô hình trên mỗi ảnh. Dice/IoU trên ảnh đang xem là số đo từng ảnh. Khi mask dự đoán và ground truth cùng rỗng, cả hai chỉ số bằng 1. Báo cáo theo lô có thêm Dice/IoU pixel gộp và tính ảnh bình thường là tô nhầm khi có ít nhất một pixel foreground dự đoán. Độ trễ đo lượt forward, RAM lấy theo RSS tiến trình, VRAM dựa trên vùng tensor PyTorch cấp phát và GFLOPs dựa trên các toán tử bộ đếm PyTorch hỗ trợ.

Trước khi chạy theo lô, backend kiểm tra ảnh đọc được, đúng kích thước và SHA-256, khớp annotation và mask, rồi bỏ ảnh trùng byte. Tập đã lọc gồm 279 ảnh có u và 281 ảnh bình thường. Web và ZIP dùng chung biểu đồ Matplotlib.

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| [Dữ liệu BTXRD](docs/btxrd_data.md) | Revision, lọc ảnh trùng và tái tạo split |
| [Thí nghiệm](docs/experiments.md) | Cấu hình train, notebook Kaggle và kết quả |
| [Nguồn và giấy phép](docs/sources.md) | Bài báo, mô hình và giấy phép đi kèm |

### Phát triển

Sau khi có môi trường Python, cài package dự án ở chế độ editable để chạy CLI và test:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m xla doctor
.\.venv\Scripts\python.exe -m pytest -q
```

Để tạo bản demo tĩnh chứa ảnh và ground truth từ dữ liệu đã có, chạy `python -m demo.build_site`.
