# 下肢姿勢識別與串口聯動系統（Python 3.11）

本專案用電腦攝像頭即時識別下肢姿勢（髖/膝/踝），判斷姿勢是否正確，並輸出矯正指令到串口，可對接 Mind+ / 行空板 K10 控制左右電機。

## 功能概覽
- 下肢關鍵點識別（只關注腿部）
- 姿勢判斷（左右膝角 + 對稱性）
- 抗抖動（角度平滑、力度平滑、狀態防抖）
- 個人化站姿校準（按 `c`）
- 串口雙協議：
  - `bin`：7-byte 二進制
  - `text`：Mind+ 友好文本（推薦）

---

## 1. 環境需求
- Python **3.11.x**（必須）
- Windows
- 攝像頭

> 可用系統 Python、venv、Conda、Pyenv 等任意方式，只要最終運行的是 Python 3.11 即可。

檢查版本：

```bash
python --version
```

輸出需為 `Python 3.11.*`。

---

## 2. 安裝依賴

```bash
pip install -r requirements.txt
```

如遇 `mediapipe` 相關問題（`no attribute 'solutions'`）：

```bash
pip uninstall -y mediapipe
pip install mediapipe==0.10.11
```

---

## 3. 快速開始（先本機識別）

```bash
python lower_limb_rehab.py --disable-serial
```

畫面資訊：
- `Posture: OK/BAD`
- `L knee / R knee`
- `Flags`
- `L/R strength`

按鍵：
- `q` / `Esc`：退出
- `c`：開始校準（預設 5 秒）
- `r`：重置校準

---

## 4. 校準使用方式

1. 站入鏡頭，確保雙腿完整可見（髖/膝/踝）
2. 保持標準站姿
3. 按 `c`
4. 保持不動約 5 秒
5. 畫面出現 `Calibration done` / `Calibrated ON ...` 即完成

可調參數：
- `--calib-duration`（秒）
- `--calib-tolerance`（角度容差）

示例：

```bash
python lower_limb_rehab.py --disable-serial --calib-duration 6 --calib-tolerance 8
```

---

## 5. 抗抖與穩定參數

- `--model-complexity`：`0/1/2`（建議 `2`）
- `--det-conf` / `--track-conf`
- `--angle-alpha`
- `--strength-alpha`
- `--stable-frames`

推薦穩定配置：

```bash
python lower_limb_rehab.py --disable-serial \
  --model-complexity 2 \
  --det-conf 0.45 --track-conf 0.5 \
  --angle-alpha 0.25 --strength-alpha 0.35 \
  --stable-frames 6
```

---

## 6. 串口協議

### 6.1 二進制（`--protocol bin`）
7 bytes：
- `AA 55 status flags left right checksum`

`flags`：
- bit0 左腿伸直
- bit1 左腿彎曲
- bit2 右腿伸直
- bit3 右腿彎曲
- bit4 低置信度

### 6.2 文本（`--protocol text`，Mind+ 推薦）
每行：

```text
S,1,F,4,L,35,R,10
```

---

## 7. Mind+ 對接（只有「收到串口信息」也可）

Python 啟動：

```bash
python lower_limb_rehab.py --serial-port COMx --baud 115200 --protocol text
```

Mind+ 邏輯：
1. 設波特率 `115200`
2. 打開 `COMx`
3. 在「收到串口信息 message」中，用 `,` 分割
4. 取：
- `status = arr[1]`
- `flags = arr[3]`
- `leftPower = arr[5]`
- `rightPower = arr[7]`
5. 根據 `flags + power` 控制電機

---

## 8. 常見問題

### Q1 識別不到腿
- 檢查鏡頭角度（雙腿需完整入鏡）
- 嘗試 `--camera 1` / `2`
- 降低門檻：`--det-conf 0.3 --track-conf 0.3 --min-visibility 0.3`

### Q2 判斷跳動
- 先做 `c` 校準
- 提高 `--stable-frames`
- 調低 `--angle-alpha`

### Q3 串口沒數據
- Python / Mind+ COM 是否一致
- 波特率是否都為 `115200`
- Mind+ 若只支援文本接收，必須用 `--protocol text`

---

## 9. 聲明

本專案為工程原型。若用於康復/醫療場景，請先進行完整安全測試與專業評估。
