# YOLOE 物件辨識 2026/8/11 更新

## Floor mask 合併與閉運算

Floor 與 Hybrid+Floor 現在都會在同一幀內進行以下處理：

```text
floor mask 1 ─┐
floor mask 2 ─┼─ 像素聯集 ─ 閉運算 ─ 單一 floor mask
floor mask 3 ─┘
```

- 所有 `floor` instance masks 合併成一張 mask。
- 使用畫面短邊約 2% 的橢圓 kernel 做一次形態學閉運算（先膨脹、再侵蝕）。
- 640×480 影像大約使用 11×11 kernel。
- 用來修補光線造成的小洞、細裂縫，以及連接距離很近的地板區塊。
- 依照合併後的 mask 重新計算一個 bounding box。
- 不會對 person、car、traffic cone、water dispenser 或 elevator entrance 套用閉運算。
- 只合併同一幀，不會把不同時間的結果累積在一起。

實際 rosbag 10 幀測試結果：

- 10/10 幀都有 floor。
- 每幀只輸出一個合併後的 floor instance。
- 推論 FPS 約 60.25。
- 模型管線 FPS 約 41.44。
- 16 項自動測試全部通過。

注意：closing kernel 太大可能把原本應分開的區域連接起來。完整影片若出現過度黏合，可將 2% 降成 1%～1.5%。Floor mask 仍是 zero-shot 外觀分割，不等於已驗證的安全可行駛區域。

## `model()`、`model.predict()`、`model.track()` 的差別

### `model(frame)`

在 Ultralytics Python API 中，基本上是 `model.predict(frame)` 的簡寫，辨識結果通常沒有差別。

### `model.predict()`

- 每一幀獨立辨識。
- 輸出 boxes、masks、classes、confidence。
- 適合目前離線影片標記，以及 Text／Visual／Hybrid Prompt 的多分支切換。
- 不保留物體跨幀 ID。

### `model.track()`

- 仍然先做 detection，再用 ByteTrack 或 BoT-SORT 關聯前後幀。
- 主要功能是替人等物體增加跨幀 ID。
- 不會直接提升 YOLOE 的分類或 segmentation 準確率，也不能保證找回模型原本漏掉的人。
- 逐幀呼叫時通常必須維持 `persist=True`。
- 相機快速轉動、遮擋與畫面抖動時仍可能更換 ID。

目前 Hybrid 管線會切換三套 Prompt：

1. Text Prompt：person、car、traffic cone，加上隱藏電梯上下文；Hybrid+Floor 另含 floor aliases。
2. water dispenser Visual Prompt。
3. elevator door／entrance Visual Prompt。

若直接讓三個分支共用 `model.track()`，Tracker 狀態可能受到不同 Prompt vocabulary 與 class ID 影響。因此目前保留 `model.predict()`。日後需要人員追蹤時，建議先合併 YOLOE 結果，再只把 person boxes 交給獨立 ByteTrack／BoT-SORT：

```text
YOLOE Hybrid predict
        ↓
合併五／六類結果
        ↓
只將 person boxes 傳入獨立 Tracker
        ↓
產生 person track ID
```

## 多張 Visual Prompt 的實際機制

### 1. 框選不是逐幀推論次數

`visual_prompts.json` 是參考標註資料庫。目前其中有：

- water dispenser：26 個框。
- elevator door／entrance：40 個框。

這不代表處理影片的每一幀會執行 66 次辨識。真正啟用哪些參考圖由 `visual_prompt_profiles/reference_evaluation.json` 的 `selected_references` 決定。

目前正式設定實際只啟用：

- water dispenser：`rosbag_water_bag07_f3800.png`。
- elevator door／entrance：`rosbag_elevator_bag02_f1620.png`。

因此 Visual 更新幀只有兩次物件推論：一次飲水機、一次電梯；不是對 26 張飲水機和 40 張電梯參考圖逐張重新辨識影片。

### 2. 參考圖在初始化時轉成 embedding

每張被選用的參考圖及其 bbox 會先送入 YOLOE Visual Prompt predictor：

```python
model.predict(
    source=reference_image,
    refer_image=reference_image,
    visual_prompts={
        "bboxes": [selected_bbox],
        "cls": [0],
    },
    predictor=YOLOEVPSegPredictor,
)
```

模型會將框內物體轉換成 Visual Prompt embedding，程式再從 `model.model.pe` 取出並保存。這個步驟發生在批次處理開始前，不會在影片每一幀重新讀取所有參考照片。

### 3. 同類多張參考圖的合併

如果 `reference_evaluation.json` 在同一類別中設定多個 `references`，程式會先分別取得每張參考圖的 embedding，再做等權重算術平均：

```python
class_embedding = torch.stack(example_embeddings).mean(dim=0)
```

- 飲水機參考 embedding 只和其他飲水機 embedding 平均。
- 電梯參考 embedding 只和其他電梯 embedding 平均。
- 飲水機與電梯不會互相平均，也不會合成同一類。
- 這不是 fine-tuning，也不會修改 YOLOE 模型權重。
- 目前是等權重平均，不會依照片清晰度自動給不同權重。

### 4. 影片推論階段

初始化後，影片推論使用已合成的每類 embedding：

```text
飲水機 embedding ─ set_classes ─ 對目前影格 predict 一次
電梯 embedding   ─ set_classes ─ 對目前影格 predict 一次
                              ↓
                       合併兩類結果
```

Hybrid 預設 `Visual interval = 5`：第 1、6、11…幀更新兩次 Visual Prompt，中間四幀沿用最近一次結果。因此增加「啟用的參考圖數量」主要增加啟動時建立 embedding 的時間；完成平均後，每個 Visual 更新幀仍然是每類一次推論。

飲水機與電梯另外有各自 confidence threshold。Confidence threshold 是輸出篩選門檻，不是參考照片的權重。

### 5. 為什麼不直接使用全部框

大量參考不一定更準。如果把模糊、過小、錯誤角度、背景比例不同或框選方式不一致的例子全部平均，可能會稀釋真正需要的特徵。較穩定的方式是每類挑選約 3～8 個清楚、角度有代表性且接近車載視角的 reference，再進行平均；若場景差異很大，後續可改成多個 prototype，而不是所有照片平均成一個 embedding。
