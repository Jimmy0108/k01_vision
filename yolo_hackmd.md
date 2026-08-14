# K01 YOLOE-26 Zero-Shot ROS2 物件辨識整理

> 最後更新：2026/08/11  
> 執行環境：Windows、本地離線 rosbag、RTX 5070 Laptop GPU  
> 專案位置：`C:\Users\jinyu\Desktop\NTUT_icar\K01\K01_yolov26`

---

## 1. 專案目標與目前完成狀態

本專案直接讀取 ROS2 Humble rosbag2 中的壓縮影像，在 Windows 本地使用 YOLOE-26 segmentation 模型進行 zero-shot 辨識，不需要啟動 ROS2，也不會控制車輛。

目前主要辨識目標為：

1. `person`
2. `car`
3. `water dispenser`
4. `traffic cone`
5. `elevator entrance`
6. 選用的 `floor`

每個 rosbag 會輸出：

- `detection.mp4`：bounding boxes、類別與 confidence。
- `segmentation.mp4`：bounding boxes 加 segmentation masks。
- `performance.json`：每個 bag 的設定、辨識數量與效能。
- 批次共同輸出根目錄中的 `batch_summary.json`。

目前已完成：

- Text Prompt zero-shot 推論。
- Prompt Profile、別名映射和隱藏干擾詞。
- 獨立 Visual Prompt 框選 GUI。
- 飲水機與電梯的 Visual Prompt embedding。
- Text＋Visual Hybrid 五類模式。
- Hybrid 加 Floor 六類模式。
- 多 rosbag 批次處理。
- GUI 模型切換、垂直捲動與影片預覽。
- preprocess／inference／postprocess／overall FPS 統計。
- 小 bounding box 過濾。
- 電梯入口 Text context gate。
- 同幀 floor masks 聯集與形態學閉運算補洞。

目前尚未完成：

- 真正可供導航使用的安全可行駛區域。
- 障礙物從 floor mask 扣除及安全距離膨脹。
- person 的跨幀 Track ID。
- 針對本場域資料的 fine-tuning。

---

## 2. YOLO26、YOLOE 與本專案模型的定位

### YOLO26

一般封閉類別 YOLO 模型使用訓練時已定義好的類別，適合固定資料集的 detection 或 segmentation。若需要新類別，通常必須蒐集資料、標註並重新訓練。

### YOLOE

YOLOE 是 open-vocabulary／promptable YOLO，可以利用文字或參考影像指定要找的目標：

- Text Prompt：例如 `person`、`traffic cone`。
- Visual Prompt：提供參考圖片及 bbox，讓模型取得目標的視覺 embedding。

Zero-shot 不代表一定準確，只代表不必先針對這批影像重新訓練。結果仍會受到光線、距離、視角、遮擋、Prompt 語意及場域差異影響。

### YOLOE-26s-seg

本專案主要使用：

```text
yoloe-26s-seg.pt
```

`s` 是速度與準確率較平衡的尺寸，`seg` 表示同一次推論會輸出 boxes 與 instance masks。GUI 也可切換 n、m、l、x，但 Hybrid、Floor 和 Visual Prompt 目前優先使用 26s。

---

## 3. 執行環境

目前確認環境：

- Python 虛擬環境：`.venv`
- PyTorch：`2.13.0+cu130`
- Ultralytics：`8.4.113`
- GPU：NVIDIA GeForce RTX 5070 Laptop GPU
- Rosbags：直接讀 rosbag2，不必在 Windows 安裝 ROS2
- 文字編碼器：`mobileclip2_b.ts`

Rosbag 資料夾必須包含：

```text
bag_folder/
├─ metadata.yaml
└─ *.db3
```

預設影像 Topic：

```text
/image_raw/compressed
```

將父資料夾本身誤當成 bag 時，若該層沒有 `metadata.yaml` 就無法直接處理。GUI 的 `Add Parent` 會遞迴找出真正的 bag 資料夾。

---

## 4. 主要程式與用途

| 檔案 | 用途 |
|---|---|
| `run_gui.bat` | 啟動整合 GUI |
| `rosbag_yolo26_gui.py` | GUI、批次佇列、模型／模式切換與影片預覽 |
| `process_rosbag_yolo26.py` | Text Prompt、Prompt Profile、Floor、批次與效能統計 |
| `process_rosbag_yoloe_hybrid.py` | Text＋Visual Hybrid、電梯 gate、結果合併 |
| `run_visual_prompt_annotator.bat` | 啟動獨立 Visual Prompt 框選 GUI |
| `visual_prompt_annotator_gui.py` | 在 reference 圖片上框飲水機與電梯 |
| `visual_prompt_profile.py` | 讀取、驗證與整理 Visual Prompt 標註 |
| `evaluate_visual_references.py` | 評估候選 reference 與 confidence |
| `process_rosbag_yoloe_visual.py` | 建立 Visual embeddings 與獨立 Visual 推論 |
| `run_visual_prompt_rosbag_gui.bat` | 啟動只辨識兩個 Visual 類別的 GUI |
| `reference_photos/visual_prompts.json` | 所有手動畫框的候選標註 |
| `visual_prompt_profiles/reference_evaluation.json` | 正式啟用的 reference 與每類門檻 |
| `visual_prompt_profiles/elevator_context_evaluation.json` | 電梯 Text context A/B 結果 |
| `計畫.md` | 開發過程、實驗與後續規劃 |

---

## 5. GUI 四種辨識模式

使用以下檔案啟動：

```powershell
.\run_gui.bat
```

| Detection mode | 說明 | 輸出類別 |
|---|---|---|
| Text Prompt — 5/6 classes | 一次 Text Prompt 推論，可使用 Profile 或自訂文字 | Profile 決定 |
| Hybrid — Text + Elevator Assist + Visual | Text 三類＋隱藏電梯 context；兩類 Visual Prompt | 五類 |
| Hybrid 6 classes + Floor | Hybrid 再加三個 floor aliases | 六類 |
| Floor — Text Prompt segmentation | 只執行地板 Text Prompt segmentation | `floor` |

建議 Hybrid＋Floor 設定：

```text
Model preset          YOLOE-26s — Balanced
Weights               yoloe-26s-seg.pt
Device                cuda:0
Image size            640
Confidence            0.30
Visual confidence     Profile thresholds
Visual interval       5
Min box area          0.20%
Max frames            0
Half precision        關閉
```

`Max frames = 0` 代表處理完整 rosbag；正整數才是測試幀數上限。

---

## 6. Text Prompt 與 Prompt Mapping

Text Prompt 會先轉成文字 embedding，再以 `model.set_classes()` 設定本次要搜尋的 vocabulary。

### Baseline

```text
person
car
water dispenser
traffic cone
elevator door
```

### Indoor precise

加入同義詞並映射回固定輸出類別，例如：

```python
("person", "person")
("people", "person")
("pedestrian", "person")

("water dispenser", "water dispenser")
("drinking water dispenser", "water dispenser")
("water cooler", "water dispenser")

("traffic cone", "traffic cone")
("safety cone", "traffic cone")

("elevator door", "elevator door")
("closed elevator doors", "elevator door")
("elevator entrance", "elevator door")
("lift doors", "elevator door")
```

這些 Prompt 仍有各自的 embedding。Mapping 只是在推論後統一顯示名稱，不會把 embedding 先加總。

### 隱藏干擾詞 `None`

```python
("regular door", None)
("glass door", None)
("metal wall", None)
("cabinet", None)
```

`None` 表示該詞會參與 open-vocabulary 類別競爭，但命中後不畫框、不計入正式類別。它不是絕對的負樣本學習，也不能保證消除誤報。

### Floor aliases

```python
("floor", "floor")
("walkable ground", "floor")
("corridor floor", "floor")
```

三個語意提示分開參與辨識，最後都顯示為 `floor`。

---

## 7. Visual Prompt 標註方式

啟動獨立標註工具：

```powershell
.\run_visual_prompt_annotator.bat
```

操作流程：

1. 選擇 `water dispenser` 或 `elevator door`。
2. 在參考照片上拖曳 bbox。
3. 電梯目前的目標是「完整電梯入口」，包含一組兩扇門、中央按鈕／樓層面板及必要的門框結構。
4. 飲水機框完整機體，避免包含太多背景。
5. 每次變更會保存至 `reference_photos/visual_prompts.json`。

原始圖片不會被裁切、畫線或覆寫。JSON 中的 `[x1, y1, x2, y2]` 是 EXIF 自動旋轉後圖片的像素座標。

目前標註資料庫包含：

- `water dispenser`：26 個框。
- `elevator door`：40 個框。

這些框是候選 reference，不代表全部都會被正式推論使用。

---

## 8. 多張 Visual Prompt 的真正機制

Visual Prompt 分成「初始化」與「影片推論」兩個階段。

### 8.1 初始化：每張啟用的 reference 獨立編碼一次

程式把參考圖與 bbox 傳入 YOLOE Visual Prompt predictor：

```python
visual_prompts = {
    "bboxes": [example["bbox"]],
    "cls": [0],
}

model.predict(
    source=image_path,
    refer_image=image_path,
    visual_prompts=visual_prompts,
    predictor=YOLOEVPSegPredictor,
    device=device,
    imgsz=imgsz,
    conf=0.01,
    verbose=False,
)

example_embedding = model.model.pe.detach().clone()
```

這一步取得框內目標的 Visual Prompt embedding，只在模型／Prompt 初始化時執行，不會在影片每一幀重跑全部參考圖。

### 8.2 同類多張 reference 採等權重平均

如果 `reference_evaluation.json` 的某一類包含 `references` 陣列，程式會分別取得每張 reference 的 embedding，再做算術平均：

```python
class_embedding = torch.stack(example_embeddings).mean(dim=0)
```

也就是：

```text
飲水機 reference 1 ─ embedding 1 ─┐
飲水機 reference 2 ─ embedding 2 ─┼─ 平均 → 飲水機 embedding
飲水機 reference 3 ─ embedding 3 ─┘

電梯 reference 1 ─ embedding 1 ─┐
電梯 reference 2 ─ embedding 2 ─┼─ 平均 → 電梯 embedding
電梯 reference 3 ─ embedding 3 ─┘
```

- 飲水機只和飲水機平均。
- 電梯只和電梯平均。
- 兩類不會混合。
- 這不是 fine-tuning，不會改變模型權重。
- 目前是等權重平均，不會自動依照片品質加權。

### 8.3 影片推論不是每張 reference 各跑一次

完成 embedding 後，每個 Visual 更新幀只有：

```text
飲水機 embedding → 對目前影格 predict 一次
電梯 embedding   → 對目前影格 predict 一次
                        ↓
                    合併結果
```

因此即使每類啟用五張 reference，影片也不是每幀執行十次；多張參考主要增加啟動時的 embedding 建立時間。

### 8.4 目前真正啟用的 reference

`visual_prompts.json` 保存全部候選框，但正式啟用項目由 `reference_evaluation.json` 的 `selected_references` 決定。目前每類只啟用一張：

| 類別 | 圖片 | bbox | confidence |
|---|---|---|---:|
| water dispenser | `rosbag_water_bag07_f3800.png` | `[244, 22, 337, 282]` | 0.20 |
| elevator door／entrance | `rosbag_elevator_bag02_f1620.png` | `[299, 110, 615, 360]` | 0.03 |

因此目前不是把全部 26／40 個框一起平均。大量 reference 不一定更準；模糊、過小、背景過多或框選定義不一致的圖片可能稀釋 embedding。建議先人工挑選每類 3～8 張清楚且接近車載視角的代表圖，再進行 A/B 評估。

---

## 9. Hybrid 五類／六類結構

### 五類 Hybrid

```text
ROS2 rosbag frame
        │
        ├─ Text Prompt，每幀執行
        │    ├─ person
        │    ├─ car
        │    ├─ traffic cone
        │    └─ elevator number display（隱藏 context）
        │
        ├─ Visual Prompt，預設每 5 幀更新
        │    ├─ water dispenser
        │    └─ elevator door reference
        │
        ├─ 電梯 gate
        │    Visual elevator candidate
        │       AND 同幀 elevator number display context
        │       → elevator entrance
        │
        ├─ 類別映射、重疊與小框過濾
        │
        └─ detection.mp4 + segmentation.mp4
```

最終五類：

```text
person
car
water dispenser
traffic cone
elevator entrance
```

Visual annotation 的內部名稱仍保留 `elevator door`，以相容既有 JSON；Hybrid 最終輸出映射成 `elevator entrance`。

### Hybrid＋Floor

Text 分支再加入：

```text
floor
walkable ground
corridor floor
```

最終多一個 `floor`，合計六類。

---

## 10. 電梯辨識的問題、測試與現行解法

### 10.1 為什麼單純 `elevator door` 不穩定

電梯門在不同建築的材質、顏色、門框、寬度與反光差異很大。車載影像又有解析度下降、運動模糊和拍攝角度偏斜，因此單純文字 Prompt 容易把藍色布告欄、牆板或一般金屬門辨識成電梯門。

目前目標已從單扇門改為「完整電梯入口」，讓 Visual Prompt 同時利用雙門比例、中間門縫、按鈕區及附近結構。

### 10.2 未採用的方案

加入以下 `None` 競爭詞沒有明顯降低 Visual 電梯誤報：

```text
blue bulletin board
blue notice board
notice board
information board
```

固定幾何條件也未採用。真實雙門入口 bbox 約為：

```text
height / width ≈ 0.79
bottom ≈ 畫面高度 75%
```

若硬性要求高瘦比例大於 1.3 或一定落到畫面 80% 以下，反而會刪掉真正的完整入口。

### 10.3 Prompt A/B 結果

抽樣測試：60 幀真電梯、100 幀藍色干擾、100 幀金屬負例。

| Prompt | 真電梯 | 藍色負例 | 金屬負例 | 結論 |
|---|---:|---:|---:|---|
| `elevator lobby @ 0.15` | 9/60 | 62/100 | 2/100 | Recall 太低、藍色誤報高 |
| `elevator hall @ 0.593` | 49/60 | 27/100 | 0/100 | 常把整個大廳當 mask |

`elevator direction indicator` 在金屬負例產生太多錯誤 context，因此移除。最後只保留：

```text
elevator number display
```

### 10.4 現行雙重確認

最終電梯 mask 只來自 Visual Prompt；Text Prompt 只做同幀 gate，不顯示 context box：

```text
Visual Prompt 找到完整電梯入口候選
                  AND
同一幀 Text Prompt 找到 elevator number display @ 0.15
                   ↓
             輸出 elevator entrance
```

舊 `elevator lobby` gate 與新 gate 的完整片段比較：

| 資料 | 舊 gate | 新 number-display gate |
|---|---:|---:|
| 真電梯 180 幀 | 25 instances | 45 instances |
| 藍色負例 300 幀 | 222 | 0 |
| 金屬負例 300 幀 | 3 | 5 |

新方案將真入口輸出增加約 80%，並把該段藍色布告欄誤報由 222 降為 0；仍有 5 個金屬場景誤報，需要加入獨立測試集、hard negatives、時間一致性或後續 fine-tuning。

注意：目前 `elevator number display` 在此場域可能實際響應電梯旁的藍色標示或立柱結構，因此這是一個場域型 context gate，不保證換建築後仍有相同效果。

---

## 11. Visual interval 與小框過濾

Hybrid 每幀執行一次 Text Prompt。Visual Prompt 預設：

```text
Visual interval = 5
```

也就是第 1、6、11…幀更新飲水機和電梯兩個 Visual 分支，中間四幀沿用最近結果。

優點：

- 大幅減少 Visual 推論次數。
- 在慢速移動場景減少框線閃爍。

限制：

- 相機快速轉彎時，沿用的 box／mask 可能短暫漂移。
- 它不是 tracking，只是複製最近一次結果到新影格。

可依需求調整：

- `1`：每幀更新，最準確但最慢。
- `3`：速度與快速鏡頭更新的折衷。
- `5`：目前推薦值。

`Min box area = 0.20%` 會移除面積太小的 boxes。以 640×480 為例，門檻約 614 像素。這項功能在模型產生結果之後才執行，所以主要減少遠距小目標、畫圖與後續處理，真正的模型提速主要來自 Visual interval。

---

## 12. Floor masks 聯集與閉運算

### 12.1 原本問題

雖然三個 floor prompts 都映射為 `floor`，但 YOLOE 仍可能因為光線、反光或地板材質把同一片地板切成多個 instance masks，mask 中也可能出現小洞。

### 12.2 現行流程

Floor 和 Hybrid＋Floor 每一幀都會執行：

```text
floor mask 1 ─┐
floor mask 2 ─┼─ 像素聯集 ─ closing ─ 單一 floor mask
floor mask 3 ─┘
```

只處理 `floor`，不會改變 person、car、traffic cone、water dispenser 或 elevator entrance。

### 12.3 程式碼

核心函式位於 `process_rosbag_yolo26.py`：

```python
def merge_and_close_floor_masks(
    result: Results,
    floor_class_name: str = "floor",
    close_kernel_pct: float = 2.0,
) -> Results:
    floor_indices = [
        index
        for index, class_id in enumerate(result.boxes.cls.int().cpu().tolist())
        if result.names[class_id] == floor_class_name
    ]

    union_mask = result.masks.data[floor_indices].amax(dim=0)

    kernel_size = max(
        3,
        int(round(min(union_mask.shape[-2:]) * close_kernel_pct / 100.0)),
    )
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    closed = cv2.morphologyEx(
        (union_mask.cpu().numpy() > 0.5).astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel,
    )
```

之後會重新計算合併 mask 的 bounding box，並使用原 floor instances 的最高 confidence。

### 12.4 Kernel 大小

預設是畫面／mask 短邊約 2% 的奇數橢圓 kernel：

- 640×480 約為 11×11。
- closing 是先膨脹、再侵蝕。
- 適合填補小洞與窄裂縫。
- 不會填補比 kernel 大很多的缺口。

若完整影片出現跨過真正障礙區的過度連接，應將 2% 調低至 1%～1.5%。此處理只改善顯示連續性，仍不能直接當成安全可行駛區域。

### 12.5 實測

使用真實 rosbag 進行 10 幀 smoke test：

- 10/10 幀都有 floor。
- 每幀只有一個合併後的 floor instance。
- Inference FPS 約 60.25。
- Model pipeline FPS 約 41.44。
- Overall FPS 約 6.26；短測包含模型首次熱機、影片建立與寫檔，不能代表完整影片穩態速度。

---

## 13. 結果合併與重疊過濾

Hybrid 將不同分支統一映射成固定 class IDs，並同步保留 boxes 與相對應 masks。

預設重疊規則：

```text
Same-class IoU threshold   0.70
Cross-class IoU threshold  0.90
```

流程會依 confidence 由高至低保留結果：

- 同類高度重疊：保留高信心結果。
- 不同類幾乎完全重疊：保留高信心結果。
- 不會因為只是部分重疊就任意刪除不同類別。

Floor 聯集是在 Hybrid 結果合併完成後執行。

---

## 14. `model()`、`model.predict()`、`model.track()`

### `model(frame)`

在 Ultralytics Python API 中基本上會進入 `predict()`，是較短的呼叫寫法，通常不會帶來不同辨識效果。

### `model.predict()`

- 每幀獨立執行 detection／segmentation。
- 回傳 boxes、masks、classes、confidence 和三階段時間。
- 適合目前離線標記和 Text／Visual Prompt 切換。
- 不保存跨幀物體 ID。

### `model.track()`

- 底層仍要先做 detection，再由 ByteTrack 或 BoT-SORT 關聯前後幀。
- 主要增加 Track ID，不會直接改善分類或 segmentation 準確率。
- 無法保證找回模型本來就漏掉的 person。
- 相機轉動、遮擋和畫面模糊時仍可能更換 ID。
- 逐幀呼叫通常需要 `persist=True`。

目前不直接把 Hybrid 三個 Prompt 分支改成 `model.track()`，因為同一個模型會在 Text、飲水機 Visual、電梯 Visual 之間切換 class vocabulary；共用 tracker state 容易讓 class ID 與軌跡互相污染。

日後需要追蹤人時，建議：

```text
YOLOE Hybrid predict
        ↓
合併五／六類 boxes 與 masks
        ↓
只取 person boxes
        ↓
獨立 ByteTrack／BoT-SORT
        ↓
輸出 person Track ID
```

如果目前只需要在離線影片中畫出人與物體，維持 `model.predict()` 較穩定。

---

## 15. FPS 與效能報告

三個模型階段取自 Ultralytics `Results.speed`：

- `preprocess`：縮放、letterbox、tensor 等模型輸入前處理。
- `inference`：神經網路 forward。
- `postprocess`：模型輸出的 NMS／結果整理。

計算方式：

```text
階段 FPS = frame_count × 1000 / 該階段累積毫秒
```

`overall FPS` 另外包含：

- rosbag 讀取與 deserialize。
- JPEG decode。
- Prompt 分支切換。
- 自訂過濾、floor closing。
- 畫框和畫 mask。
- 兩部 MP4 編碼與寫檔。

所以 overall FPS 一定比單純 inference FPS 更接近實際離線處理速度。Ultralytics 的 `postprocess` 不包含 `result.plot()` 和影片編碼。

Hybrid 的 `performance.json` 也會分開記錄：

```text
timing.passes.text
timing.passes.visual_water_dispenser
timing.passes.visual_elevator_door
```

短測參考：

| 模式 | Model pipeline FPS | Overall FPS |
|---|---:|---:|
| Text 三類 | 59.92 | 19.05 |
| Hybrid，Visual interval 1 | 18.50 | 13.46 |
| Hybrid，Visual interval 5＋小框 0.20% | 49.50 | 31.50 |

不同 rosbag、物體數量、GPU 熱機與影片編碼都會影響數值，正式比較應使用相同 bag、模型、imgsz、confidence 和 frame 範圍。

---

## 16. 批次處理與完整影片

GUI：

1. `Add Bag` 加入單一 rosbag。
2. `Add Parent` 遞迴加入父資料夾內所有有效 bags。
3. `Remove Selected` 移除選取項目。
4. `Clear` 清空佇列。
5. `Output folder/root` 有填寫時，多 bag 會建立編號子資料夾。
6. `Max frames = 0` 處理完整影片。
7. 單一 bag 失敗時會記錄原因並繼續下一個。

Text CLI 範例：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py `
  "C:\path\to\bag" `
  --weights .\yoloe-26s-seg.pt `
  --device cuda:0 `
  --imgsz 640 `
  --prompt-profile indoor_precise `
  --max-frames 0
```

Floor CLI 範例：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py `
  "C:\path\to\bag" `
  --weights .\yoloe-26s-seg.pt `
  --device cuda:0 `
  --prompt-profile floor `
  --max-frames 0
```

Hybrid＋Floor CLI 範例：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yoloe_hybrid.py `
  "C:\path\to\bag" `
  --weights .\yoloe-26s-seg.pt `
  --device cuda:0 `
  --imgsz 640 `
  --annotations .\reference_photos\visual_prompts.json `
  --reference-selection .\visual_prompt_profiles\reference_evaluation.json `
  --visual-interval 5 `
  --min-box-area-pct 0.20 `
  --include-floor `
  --max-frames 0
```

---

## 17. 常見問題

### GUI 顯示 `metadata.yaml not found`

加入的是父資料夾而不是真正的 rosbag。請使用 `Add Parent`，或加入實際含有 `metadata.yaml` 和 `.db3` 的子資料夾。

### 處理後影片很短

檢查 `Max frames`。`100` 只處理 100 幀；30 FPS 約 3.33 秒。設為 `0` 才處理完整 bag。

### 有類別 Prompt，但影片沒有該物體

Prompt 只是搜尋清單，不代表影片一定要產生該類結果。已知影片中沒有電梯、車或其他物體時，0 detections 可能是正確結果。

### 影片沒有框

依序檢查：

1. `segmentation.mp4` 和 `detection.mp4` 是否選對。
2. confidence 是否太高。
3. Visual reference 是否真的被 `reference_evaluation.json` 選用。
4. Topic 是否正確。
5. `Min box area` 是否移除目標。
6. 電梯是否被 Text context gate 拒絕。

### 26n 還是 26s

26n 較快，但對飲水機、完整電梯入口和 floor 等非典型類別通常較弱。目前 Hybrid、Visual 和 Floor 建議使用 26s；若仍不足，再以同一測試集比較 m，而不是只看單一畫面。

### 提高 confidence 的影響

- 提高：通常降低誤報，但增加漏報。
- 降低：通常提高召回率，但增加誤報。
- 飲水機與電梯不應強迫共用同一門檻，因此 GUI 的 `Visual confidence = Profile thresholds` 會使用每類獨立設定。

---

## 18. 可行駛區域的後續設計

目前 `floor` 只是地板外觀 mask，不能直接等同可安全行駛區域。離線影片標記可以依序做：

```text
floor union + closing
        ↓
限制有效 ROI／地面透視範圍
        ↓
扣除 person、car、traffic cone 等障礙物接地區
        ↓
依安全距離膨脹障礙區
        ↓
時間平滑
        ↓
輸出可行／不可行／未知區域 overlay
```

若未來要真正提供車輛導航，還需要相機標定、地面投影、距離尺度、車體寬度、安全 margin 和失效保護，不能只依 zero-shot segmentation mask。

---

## 19. 提升辨識率與 Fine-tuning 規劃

### 先建立獨立測試集

至少分成：

- True positives：不同距離、角度與光線的正確物體。
- Hard negatives：普通門、藍色布告欄、櫃子、販賣機、反光牆面。
- Train／validation／test 來源分離，避免使用同一影片截圖同時當 reference 和測試答案。

### Prompt／Visual 階段

1. 固定相同測試片段。
2. 比較 Prompt、reference 組合與 confidence。
3. 記錄 Precision、Recall、F1，而不是只看影片感覺。
4. 每類挑選 3～8 張高品質 reference。
5. 若一個平均 embedding 無法同時涵蓋手機與車載視角，改用多 prototype，不要無限制平均。

### Fine-tuning 階段

可以先完成離線可行駛區域顯示，再進行最後 fine-tuning。建議標註：

- `person`
- `car`
- `water_dispenser`
- `traffic_cone`
- `elevator_entrance`
- 視任務決定 `floor`／`drivable_floor`

Fine-tuning 是修改模型權重；Visual Prompt 只是提供推論時的 reference embedding，兩者不可混為一談。

---

## 20. 2026/08/11 最新程式變更摘要

### `process_rosbag_yolo26.py`

- 新增 `merge_and_close_floor_masks()`。
- 將每幀所有 floor instance masks 做像素聯集。
- 使用短邊約 2% 的橢圓 kernel 做 closing。
- 重算 floor bounding box，confidence 採原 floor 最高值。
- Text／Floor 模式在小框過濾後套用。

### `process_rosbag_yoloe_hybrid.py`

- Hybrid＋Floor 合併所有分支後套用 floor union＋closing。
- 電梯最終輸出改為 `elevator entrance`。
- Visual 電梯候選必須通過同幀隱藏 `elevator number display @ 0.15`。
- `elevator-gate-iou = 0` 代表目前驗證過的同幀確認策略。
- 保留小型 context detection 供 gate 使用，再對正式輸出套用 `Min box area`。

### `process_rosbag_yoloe_visual.py`

- 每個 reference bbox 獨立產生 Visual embedding。
- 同一類多 reference 使用 `torch.stack(...).mean(dim=0)` 等權重平均。
- 飲水機與電梯使用不同 embedding，影片 Visual 更新幀分別推論一次。

### `rosbag_yolo26_gui.py`

- 支援 Text、Hybrid、Hybrid＋Floor、Floor 四種模式。
- 支援模型 preset、批次 rosbag、完整影片與輸出預覽。
- 左側設定區可垂直捲動。
- Hybrid 日誌會顯示 Visual interval、小框門檻與隱藏電梯 gate。

### 測試

目前以下測試共 16 項通過：

```powershell
.\.venv\Scripts\python.exe -m unittest -v `
  test_hybrid_pipeline.py `
  test_prompt_profiles.py `
  test_visual_prompt_annotator.py
```

另已完成 Python compile 驗證，以及真實 rosbag 的 floor closing smoke test。

---

## 21. 目前建議的下一步

1. 使用 `Hybrid 6 classes + Floor` 跑完整 rosbag。
2. 人工檢查 floor closing 是否跨接不應合併的區域。
3. 將 floor kernel 2% 與 1%～1.5% 做固定片段比較。
4. 整理電梯剩餘金屬誤報的 hard-negative 幀。
5. 從現有 26／40 個候選框挑選每類 3～8 張代表 reference，和目前單張正式設定做 A/B。
6. 若需要 person ID，在 Hybrid 合併結果後加入獨立 tracker。
7. 最後建立固定 train／validation／test 資料，再決定是否 fine-tune。

目前架構的核心分工是：

```text
Text Prompt      → 通用類別與語意搜尋
Visual Prompt    → 場域特定外觀
Hidden Context   → 電梯候選誤報抑制
Prompt Mapping   → 統一輸出名稱
Floor Closing    → 同幀地板 mask 顯示修補
Hard Negatives   → 找出仍需 fine-tuning 的失敗案例
```
