# 期末簡報數字核對

數據詳見 [核對 JSON](stereo-audit.json)，重算入口為 [audit_stereo_results.py](../tools/audit_stereo_results.py)。以下區分原始紀錄、檔案時間估算與本次 CPU 重測。

## 1. 單 seed 的 test 結果

每個 seed 使用同一 seed 的第 1、8 層 head，依原規則融合，並在獨立 calibration 組重新校準門檻。表中為受擾 test 裁切的有效像素加權結果。重算的六 head 集成輸出與封存輸出最大差值為 0。

| Seed | KITTI 從頭訓練 D1（%） | Sintel 從頭訓練 Abs（px） | KITTI 微調 D1（%） | Sintel 微調 Abs（px） |
| --- | ---: | ---: | ---: | ---: |
| 17 | 24.9440 | 7.4897 | 23.0540 | 9.1930 |
| 43 | 24.8432 | 7.4875 | 23.1895 | 9.2467 |
| 89 | 22.7562 | 7.5832 | 22.9249 | 9.5306 |
| 原報告六 head 集成 | 24.9545 | 7.5120 | 23.0745 | 9.1930 |

單 seed 結果是補充分析，原報告的主要方法採六 head 集成。不可依這次 test 結果挑選 seed 後宣稱為獨立驗證。

## 2. 三候選與特徵準備時間

| 資料集 | 檔案時間差 | 納入影像對 |
| --- | ---: | ---: |
| KITTI | 約 6 分 44 秒 | 142 |
| Sintel | 約 8 分 37 秒 | 184 |

取本機 `runs/<資料集>/features.npz.parts/recipe.json` 寫入至 `features.npz` 完成的檔案時間差。流程包含原生及四種強度 2 擾動的三候選推論、特徵抽取和寫檔。時間可能包含中斷或續跑間隔，未單獨測量三候選或 GPU 核心時間。

## 3. GPU 型號與數量

兩個資料集的準備 recipe 和 [KITTI](../runs/kitti/full_frame/recipe.json)、[Sintel](../runs/sintel/full_frame/recipe.json) 全圖 recipe 均記錄 `NVIDIA GeForce RTX 4090`。程式每次使用一個 CUDA device。主機實際裝有幾張卡及是否有其他程序同時使用，現有紀錄無法確認。

## 4. CroCo GPU 記憶體

這次 KITTI、Sintel 的紀錄沒有保存峰值。原版 [COMPUTE.md](../COMPUTE.md) 的 RTX 3090 參考測量為四對 1080p、FP32 的 6.821 GiB allocated，以及單對、BF16 的 2.115 GiB allocated。這些數字不適用於宣稱本次 RTX 4090 的峰值。

## 5. Selector CPU 與訓練時間

本次重測主機回報 Intel Core i9-14900KF，PyTorch intra-op 設為 2 threads，OMP、OpenBLAS、MKL 環境變數均設為 2。原始報告的訓練指令也設定這三個變數為 2，歷史紀錄未保存 CPU 型號或訓練秒數。

| 資料集 | From scratch 80 epochs | Spring fine-tune 20 epochs |
| --- | ---: | ---: |
| KITTI | 4.330 秒 | 0.889 秒 |
| Sintel | 5.590 秒 | 1.397 秒 |

上述為本次重測六個 head 的循序總時間，包含各 head 初始化、訓練及保留組預測。資料載入、Spring 權重載入、門檻校準和存檔未計入。第一個 head 可能包含最佳化器首次初始化的額外成本。不同執行的時間可能不同。

## 6. 原生解析度單對延遲

KITTI 與 Sintel 的 [KITTI 全圖結果](../runs/kitti/full_frame/results.json) 和 [Sintel 全圖結果](../runs/sintel/full_frame/results.json) 保存了抽樣影像的預測評分，未保存端到端延遲。此次核對環境無可用 NVIDIA GPU，無法提供可信的單對秒數。量測時需包含 selector 投票及選定影像的 CroCo 分塊推論，並明確記錄硬體、精度、重疊率與計時範圍。

## 7. KITTI 原生尺寸

逐一讀取 142 對有 raw drive 對應的左影像尺寸。

| H×W | 對數 |
| --- | ---: |
| 370×1224 | 1 |
| 374×1238 | 10 |
| 375×1242 | 130 |
| 376×1241 | 1 |

最小為 370×1224。最高為 376，最寬為 1242，兩者出現在不同影像。

## 8. 補充實驗與紀錄

原報告已涵蓋下列補充實驗。完整逐筆資料可查對各目錄。

| 實驗 | 結果位置 |
| --- | --- |
| Spring warm-start | `runs/{kitti,sintel}/transfer/` |
| Harm check、KITTI D1 校準與 oracle | `runs/{kitti,sintel}/evidence/gate.json` |
| 擾動強度 1、3 | `runs/{kitti,sintel}/evidence/severity_summary.json` |
| 空間誤差分析 | `runs/{kitti,sintel}/spatial.json` |
| 原生全圖抽樣 | `runs/{kitti,sintel}/full_frame/results.json` |
| 本次單 seed 重算與 CPU 計時 | [stereo-audit.json](stereo-audit.json) |

未找到其他獨立實驗的明確紀錄。

## 重算方式

準備 README 中的環境、模型權重及兩個 `runs/<資料集>/features.npz`。完整特徵與原始資料未納入分支。以下指令會讀取已保存的 head，並額外重訓以測量 CPU 時間。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python tools/audit_stereo_results.py --threads 2 --time-training > runs/stereo-audit-rerun.json
```

若本機保有原始資料與準備紀錄，可加上 `--kitti-root /path/to/KITTI2015 --local-preparation-timestamps` 核對尺寸與時間差。KITTI root 應包含 devkit mapping，才能重現 142 對的篩選。
