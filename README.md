# K01 YOLOE-26 Zero-Shot Offline ROS2 Pipeline

這個專案會離線讀取 ROS2 Humble 的 rosbag2 壓縮影像，使用 YOLOE-26 的文字 prompt 做 zero-shot instance segmentation，並輸出兩部影片：

- `detection.mp4`：bounding boxes
- `segmentation.mp4`：bounding boxes 與 segmentation masks

## Zero-shot prompts

預設辨識目標為：

- `person`
- `car`
- `water dispenser`
- `traffic cone`
- `elevator door`

程式載入 `yoloe-26n-seg.pt` 後，會呼叫 `model.set_classes(...)` 設定文字 prompt。這些 prompt 不受 COCO 固定類別限制，不需要先為五個類別重新訓練。

YOLOE 的單次推論同時產生 boxes 與 masks，因此不再分別執行 detection 和 segmentation 模型。

## Environment

使用專案內的 `.venv`。目前確認的主要套件與硬體狀態：

- PyTorch `2.13.0+cu130`
- CUDA 可由 PyTorch 使用
- Ultralytics `8.4.113`
- NVIDIA GeForce RTX 5070 Laptop GPU
- Rosbags（直接讀取 rosbag2，不需要在 Windows 安裝 ROS2）

## Usage

PowerShell：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py "C:\path\to\rosbag_folder"
```

或：

```powershell
.\run_rosbag_yolo26.bat "C:\path\to\rosbag_folder"
```

多個 rosbag 批次處理：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py `
  "C:\bags\bag_001" `
  "C:\bags\bag_002" `
  "C:\bags\bag_003" `
  --output-dir "C:\bags\yoloe_batch_output" `
  --device cuda:0
```

模型與 prompts 在整個 batch 只載入一次，rosbag 依輸入順序逐一處理。共同輸出根目錄會包含：

```text
001_bag_001_yoloe-26n-seg_output/
002_bag_002_yoloe-26n-seg_output/
003_bag_003_yoloe-26n-seg_output/
```

若未指定 `--output-dir`，每個 bag 會依模型寫入自己的 `<bag>/<weights_stem>_output`，例如 `yoloe-26s-seg_output`。單一 bag 失敗會記錄錯誤並繼續後續工作；CLI 最後會以非零 exit code 表示整批曾有失敗。

目前已快取 `yoloe-26n-seg.pt` 與文字編碼器 `mobileclip2_b.ts`。若檔案不存在，Ultralytics 會在第一次執行時自動下載，並可能安裝 YOLOE 所需的 CLIP 套件。

自訂 prompts（PowerShell 中每個含空白的 prompt 要加引號）：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py "C:\path\to\rosbag_folder" `
  --prompts person car "water dispenser" "traffic cone" "elevator door"
```

啟動 GUI：

```powershell
.\run_gui.bat
```

GUI 的 `Text prompts` 欄位使用逗號分隔，可直接修改 zero-shot 類別。

`Detection mode` 可選：

- `Text Prompt — 5/6 classes`：維持單次 Text Prompt 推論，可使用五類或新增的六類 Prompt Profile。
- `Hybrid — Text + Elevator Assist + Visual`：同一幀以 Text Prompt 辨識 `person`、`car`、`traffic cone`；Visual Prompt 分別提出 `water dispenser` 與完整電梯入口候選。電梯候選必須在同幀通過隱藏的 `elevator number display` Text Prompt（confidence 0.15）確認才輸出；上下文框本身不會顯示，最終電梯標籤為 `elevator entrance`。
- `Hybrid 6 classes + Floor`：沿用 Hybrid 的飲水機與電梯門 Visual Prompt，Text 分支另外加入 `floor`、`walkable ground`、`corridor floor`，三個提示統一映射為第六類 `floor`。輸出資料夾為 `<weights_stem>_hybrid_floor_output`。

`Hybrid 6 classes + Floor` 使用相同的電梯雙重確認：Visual Prompt 提出完整入口後，同幀必須出現 confidence 0.15 的 `elevator number display` 上下文。這個上下文保留在小框過濾前供 gate 使用，但映射為隱藏類別，不會畫到影片。
- `Floor — Text Prompt segmentation`：獨立以 `floor`、`walkable ground`、`corridor floor` 三個 Text Prompt 搜尋地板，三種提示的輸出統一映射為 `floor`，輸出獨立的 detection 與 segmentation 影片。

Floor 模式與 `Hybrid 6 classes + Floor` 會在每一幀把所有同名 `floor` instance masks 做像素聯集，合成單一 floor mask，再以影像短邊約 2% 的橢圓 kernel 執行一次 closing（膨脹後侵蝕）。這可連接光影造成的窄裂縫並填補小洞，但不會跨幀累積，也不會對 person、car 等其他類別套用閉運算。

切換到 Hybrid 時，GUI 會自動由 26n 改選已完成參考照片評估的 `YOLOE-26s`、固定三個 Text 類別、啟用 Visual annotations／Reference evaluation／Visual confidence／Visual interval／Min box area，並停用 FP16。輸出資料夾使用 `<weights_stem>_hybrid_output`，不會覆蓋 Text 或獨立 Visual 結果。

CLI 要執行包含 floor 的六類 Hybrid，可在 Hybrid 指令加上 `--include-floor`；Visual confidence 未指定時會使用 `reference_evaluation.json` 中飲水機與電梯門各自的建議門檻。

切換到 Floor 時，GUI 會固定三個地板 prompts、關閉 Visual Prompt 設定並自動從 26n 改用 `YOLOE-26s`。輸出資料夾使用 `<weights_stem>_floor_output`。這是 zero-shot 地板外觀分割，不等於已驗證的安全可行駛區域；目前沒有加入障礙物扣除、相機標定或安全邊界。

左側 `Input and Run` 設定區支援滑鼠滾輪及垂直捲軸；當視窗高度不足時，各欄位會維持正常高度而不再被壓縮。`Run Processing`、進度條與 `Run Log` 固定顯示在捲動區外。

`Model preset` 可直接切換：

- YOLOE-26n：最快
- YOLOE-26s：速度與準確率平衡
- YOLOE-26m：較高準確率、較慢
- YOLOE-26l：大型模型
- YOLOE-26x：最大、最慢
- Custom weights：開放 `Weights` 欄位並可 Browse 自訂 `.pt`

Preset 權重不在本機時，Ultralytics 會在第一次執行下載。輸出名稱包含模型 stem，避免 n/s 批次結果互相覆蓋；若使用者明確指定相同的單 bag output folder，仍應自行避免覆寫。

GUI 批次操作：

1. 使用 `Add Bag` 加入單一 rosbag；若誤選 `demo2` 這類父資料夾，GUI 也會自動遞迴展開。也可直接用 `Add Parent` 加入其下所有含 `metadata.yaml` 的 bags。
2. 可複選後按 `Remove Selected`，或用 `Clear` 清空。
3. `Output folder/root` 留白時，各自輸出到 bag 內；有填寫時，多 bag 會建立編號子資料夾。
4. 按 `Run Processing` 後依序處理，完成影片會按輸出資料夾分組列在右側。

處理期間每 50 幀會在 Run Log 顯示：

- `preprocess`：Ultralytics 模型前處理的累積時間、平均 ms/frame 與 FPS
- `inference`：YOLOE forward inference 的累積時間、平均 ms/frame 與 FPS
- `postprocess`：Ultralytics 結果後處理的累積時間、平均 ms/frame 與 FPS
- `overall`：rosbag deserialize/JPEG decode、模型三階段、繪圖與雙 MP4 寫檔全部包含的速度

三階段直接取自每幀 `Results.speed`。其中 `postprocess` 不包含 `result.plot()` 與影片編碼；這些額外工作只反映在 `Overall pipeline FPS`。結束時另顯示三階段合計的 `Model pipeline` time、ms/frame 與 FPS。

每個 bag 的輸出資料夾會保存 `performance.json`；指定共同 batch output root 時，根目錄另存 `batch_summary.json`，可長期比較每個 bag 的三階段效能與偵測統計。

### Hybrid 五類模式

Hybrid 的 Visual Prompt 支援同一類別使用多張參考圖。`reference_evaluation.json` 可在類別下加入 `references` 陣列；程式會在初始化時分別取得手機與車載參考特徵，再平均成單一類別 embedding，因此每次 Visual 更新仍然只推論一次，不會因參考圖數量增加而降低逐幀 FPS。增加的成本只發生在啟動初始化。

目前電梯類別的目標定義為「完整電梯入口區域」：同一組兩個門、中央上下樓／樓層面板，以及辨識所需的鄰近門框結構。Visual Prompt 負責最終入口 mask；Text 分支只使用隱藏的 `elevator number display` 做同幀確認。A/B 測試顯示單純加入 `blue bulletin board` 等 `None` 干擾詞不會降低電梯誤報；而固定高瘦／落地幾何規則會刪掉真實雙門入口，因此兩者都未採用。

目前正式參考經新照片與車載幀回歸後，兩類都優先使用實際車載視角：飲水機使用 `rosbag_water_bag07_f3800.png`，電梯門使用 `rosbag_elevator_bag02_f1620.png`。新手機照片保留作跨場景評估與未來 fine-tuning，暫不融合，因為測試中融合會降低飲水機遠距信心並增加電梯門寬框誤判。GUI 的 `Visual confidence` 預設顯示 `Profile thresholds`，代表飲水機使用 0.20、電梯門使用 0.10；輸入非零數值才會用同一門檻覆蓋兩類。

Hybrid 每幀執行一次 Text；預設 `Visual interval = 5`，只在第1、6、11⋯幀執行飲水機與電梯門的兩次 Visual Prompt，中間四幀沿用最近一次 Visual 結果，避免框線閃爍。若相機快速轉動造成短暫位置漂移，可改成 interval 3；設成1則回到每幀三次推論的最高更新率模式。

`Min box area` 預設0.20%，會從合併輸出、統計與後續處理移除面積小於整張影像0.20%的 boxes；以640×480為例約614像素。設成0可停用。尺寸必須在模型產生box後才能判斷，因此這項過濾主要降低遠距小物體、畫框及後續處理負擔，Visual interval才是主要的模型提速來源。

合併時會統一映射為 `person`、`car`、`water dispenser`、`traffic cone`、`elevator entrance`，並以高信心框優先做同類重複框及近乎完全重疊的跨類衝突過濾。`detection.mp4` 與 `segmentation.mp4` 都會使用合併後的五類結果。

`performance.json` 除了三次推論合計的 preprocess／inference／postprocess／model pipeline／overall FPS，也會在 `timing.passes` 分別記錄 Text、飲水機 Visual、電梯門 Visual 的三階段時間。

RTX 5070 Laptop、YOLOE-26s、imgsz 640、相同30幀 rosbag 初測：

| 模式 | Preprocess ms/frame | Inference ms/frame | Postprocess ms/frame | Model pipeline FPS | Overall FPS |
|---|---:|---:|---:|---:|---:|
| Text 3類，單次推論 | 1.982 | 13.245 | 1.461 | 59.92 | 19.05 |
| Hybrid 5類，Visual interval 1 | 3.068 | 48.504 | 2.471 | 18.50 | 13.46 |
| Hybrid 5類，Visual interval 5＋小框0.20% | 1.326 | 17.505 | 1.372 | 49.50 | 31.50 |

Visual interval由1改為5後，這次短測的model pipeline由18.50提升到49.50 FPS，overall由13.46提升到31.50 FPS；30幀中Visual實際更新6幀、沿用24幀。短測數值會受GPU熱機、畫面物件數量與影片編碼影響，完整批次應以各輸出的 `performance.json` 為準。

## Expected bag layout

rosbag 資料夾至少應包含：

- `metadata.yaml`
- 一個或多個 `.db3` 檔案

預設影像 topic 是 `/image_raw/compressed`，可由 CLI 的 `--topic` 或 GUI 修改。

## Outputs

未指定輸出位置時，預設輸出到 rosbag 資料夾內的 `<weights_stem>_<prompt_profile>_output`，例如 `yoloe-26s-seg_indoor_precise_output`。可透過 `--output-dir` 或 GUI 更改。

## Prompt Profile

GUI 的 `Prompt profile` 提供四種模式：

- `Baseline — Original 5 classes`：原始五個提示詞，不使用別名或干擾詞。
- `Indoor precise — Aliases + distractors`：加入室內場景別名與常見混淆物。別名會合併回五個正式類別；`poster`、`cabinet`、`regular door`、`metal door`、`stainless steel door`、`digital lock door` 等干擾類別參與模型判斷，但不會畫在輸出影片。
- `Indoor complete — 6 classes + door distractors`：同一次 Text Prompt 推論辨識 `person`、`car`、`water dispenser`、`traffic cone`、`elevator door`、`floor`；三個 floor 提示會合併成 `floor`，並使用上述門類干擾詞降低一般金屬門誤報。GUI 選取時會自動將 Confidence 設為 `0.30`。
- `Custom — Edit prompts manually`：解除 Text prompts 欄位鎖定，完全使用手動輸入；Custom 不做自動別名合併。

建議使用同一段 rosbag、相同模型、Image size、Confidence 與 Max frames，分別跑 Baseline 和 Indoor precise，比較誤報與漏報。未指定明確 output root 時，資料夾名稱包含 profile，例如：

```text
yoloe-26s-seg_baseline_output
yoloe-26s-seg_indoor_precise_output
```

CLI 也可使用：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py "C:\path\to\rosbag" `
  --weights yoloe-26s-seg.pt `
  --prompt-profile indoor_precise `
  --max-frames 300
```

六類室內模式的 CLI 範例：

```powershell
.\.venv\Scripts\python.exe .\process_rosbag_yolo26.py "C:\path\to\rosbag" `
  --weights yoloe-26s-seg.pt `
  --prompt-profile indoor_complete `
  --conf 0.30
```

輸出資料夾預設為 `yoloe-26s-seg_indoor_complete_output`。`floor` 是 zero-shot 外觀分割結果，不代表已驗證的安全可行駛區域。

GUI 的 `Min box area` 可用於 Text、Floor 與 Hybrid 模式；例如 `0.20%` 會移除 bounding box 面積小於整張影像 `0.20%` 的結果，設為 `0` 則停用。CLI 對應參數為 `--min-box-area-pct`。

## Accuracy note

Zero-shot 代表不需針對本資料集訓練，但辨識率仍會受相機視角、物體大小、光線與 prompt 用詞影響。尤其 `water dispenser` 和 `elevator door` 的外觀差異大，實際 rosbag 測試後可能需要調整同義 prompt、信心門檻，或進一步以資料集 fine-tune。

Prompt 清單只是要模型搜尋的 vocabulary，不代表輸入影片一定含有這些物體；某類偵測數量為 0 可能是完全正確的結果。是否誤檢或漏檢應以已知錄影內容或標註資料判定。

## Independent Visual Prompt annotation GUI

Visual Prompt 參考照片的手動框選使用獨立程式，不會加進原本 rosbag 推論 GUI：

```powershell
.\run_visual_prompt_annotator.bat
```

若專案內存在 `reference_photos`，啟動後會自動載入。也可按 `Open Reference Folder` 改選其他資料夾。

操作方式：

1. 在右側選擇下一個框的類別：`water dispenser` 或 `elevator door`。
2. 在照片上按住滑鼠左鍵拖曳，框緊完整物體。
3. 一張照片有兩個電梯入口時，分別建立兩個框。
4. 單擊既有框或從右側清單選取後，可使用 `Delete Selected Box`。
5. `Previous`／`Next` 切換照片；每次變更都會自動保存，也可按 `Save visual_prompts.json`。

標註儲存在參考照片資料夾內的 `visual_prompts.json`，座標格式為 EXIF 自動旋轉後影像上的 `[x1, y1, x2, y2]`。原始 JPG 不會被裁切、畫框或覆寫。此 GUI 只負責建立與修改標註；Visual Prompt rosbag 推論由下方的另一個獨立 GUI 執行。

### Visual Prompt rosbag GUI

完成照片標註後，使用另一個獨立 GUI 執行 rosbag：

```powershell
.\run_visual_prompt_rosbag_gui.bat
```

預設會載入：

- `reference_photos/visual_prompts.json`
- `visual_prompt_profiles/reference_evaluation.json`
- `yoloe-26s-seg.pt`
- CUDA、imgsz 640
- 自動評估得到的每類 confidence（目前兩類皆為 0.50）

先用 `Add Bag` 或 `Add Parent` 加入 rosbag。GUI 預設 `Max frames = 0 (Full bag)`，會處理每個 rosbag 的全部影像；只有需要快速短測時才改成 100 等正整數。此流程目前只輸出 `water dispenser` 與 `elevator door`，兩個類別使用獨立 Visual Prompt embedding 各推論一次後合併，因此推論時間約為單次模型兩倍。它不使用 FP16，以避開目前 YOLOE prompt embedding 的 dtype 衝突。

每個輸出資料夾包含 `detection.mp4`、`segmentation.mp4`、`performance.json`。報告包含參考照片、bbox、門檻、參考照片驗證指標、Visual Prompt 初始化時間，以及 preprocess／inference／postprocess／overall FPS。

重新評估參考照片可執行：

```powershell
.\.venv\Scripts\python.exe .\evaluate_visual_references.py `
  --annotations .\reference_photos\visual_prompts.json `
  --weights .\yoloe-26s-seg.pt `
  --device cuda:0
```
