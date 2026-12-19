# 跨資料集立體匹配實驗

本次已在本機資料與權重上完成 KITTI 2015、MPI Sintel Stereo 的獨立選擇器訓練與保留測試。主要結果是：KITTI 的重新訓練版本很保守，擾動影像 D1 由 **25.2484% 降至 24.9545%**（下降 0.2939 個百分點）；Sintel 擾動影像平均絕對視差誤差由 **9.5306 降至 7.5120 px**（下降 21.18%）。兩個從頭訓練的目標版本都讓所有未加擾動測試裁切保持原樣。這些結果支持「特定噪聲下有幫助」，尚不支持「跨資料集全面優於原版 Spring 選擇器」。

## 立體匹配在做什麼

兩個並排的鏡頭同時拍攝同一場景。把影像校正到對應點位於同一橫列後，立體匹配要從左圖找到右圖中的同一個場景點。圖中左圖的橘點在第 120 欄，右圖的橘點在第 100 欄，所以視差是 **120 − 100 = 20 px**。對左圖每個位置做這件事，就能得到一張視差圖。在焦距與兩個鏡頭的間距固定時，越近的物體通常有越大的視差。

![校正後的左右影像示意。同一個點在左圖 x=120、右圖 x=100，因此視差為 20 像素](figures/stereo-disparity-intro.png)

## Abs 和 D1 怎麼算

令 `e(i) = |預測視差 − 真值視差|` 為第 `i` 個有效像素的誤差，`N` 為有效像素數。先定義兩個指標，再用同一組像素算一次。

- **Abs（px）** `= (Σ e(i)) ÷ N`，即有效像素的平均絕對視差誤差。
- **D1（%）** `= (大錯誤像素數 ÷ N) × 100%`。當 `e(i) > 3 px` 且 `e(i) > 0.05 × |真值視差|` 時，該像素記為一次大錯誤。

| 有效像素 | 真值視差 | 預測視差 | 絕對誤差 | 真值的 5% | 算 D1 錯誤？ |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 20 px | 24 px | 4 px | 1 px | 是，4 同時超過 3 和 1 |
| B | 100 px | 104 px | 4 px | 5 px | 否，4 還沒超過 5 |

這個教學例子只有兩個有效像素，因此 **Abs = (4 + 4) ÷ 2 = 4 px**，**D1 = (1 ÷ 2) × 100% = 50%**。兩個指標都越低越好。本報告的主要比較在 **Spring 與 Sintel 用 Abs**，**KITTI 用 D1**。Spring 官方 Stereo 榜可查看 1px、Abs 與 D1 等指標，RoCo-Spring 官方挑戰採 **RbS** 排名。  
[Spring 官方 Stereo 指標](https://spring-benchmark.org/stereo) · [RoCo-Spring 官方排名](https://roco-spring.github.io/#winners) · [KITTI 官方 Stereo 指標](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) · [專題的指標實作](../stablebridge/data.py)

## RoCo‑Spring Workshop

RoCo‑Spring（The Robust Correspondence Challenge）是 **NeurIPS 2026** 的競賽 workshop，於 2026 年 12 月 12 日在雪梨舉行。三個量化賽道是 Optical Flow、Stereo Matching 與 Scene Flow，另有 Exploration Track。共同問題是影像遇到噪聲、模糊、壓縮、天候等擾動時，模型能否維持可靠的影像對應。原始 Spring 提供標註，RobustSpring 在此基礎上加入 20 種擾動。官方評估兼顧原生影像準確度與加擾動後輸出是否穩定。  
[RoCo‑Spring 官方 workshop 與賽道](https://roco-spring.github.io/) · [Spring／RobustSpring 官方說明](https://spring-benchmark.org/)

CroCo‑StableBridge 原論文參加 **Stereo Matching** 賽道。課程實驗把這個前處理選擇方法用在真實道路的 KITTI 和合成動畫的 Sintel，檢查各自重訓的成效。  
[CroCo‑StableBridge 原論文](paper.pdf)

## 三個資料集在專題裡的角色

立體匹配從同一時刻的左、右影像估計視差，可用來推算深度。這三個資料集都提供立體影像，但影像來源、標註和在本專題裡的角色不同。

![Spring、KITTI 與同一 Sintel 幀的 Clean、Final 渲染](figures/stereo-datasets-web.webp)

| 資料集 | 影像及視差標註 | 在本專題中的角色 |
| --- | --- | --- |
| **Spring／RobustSpring** | Blender 動畫的高解析度立體影像。Spring 提供左右視差，RobustSpring 在 Spring 上加入 20 種擾動。 | 原論文開發 selector 的來源。課程實驗使用發行版作為直接遷移與微調的起點。 |
| **KITTI 2015 Stereo** | 實車拍攝的道路影像，含移動車輛等物體。官方提供 200 組有標註訓練影像，本專題以能對回車程的 142 組切分。 | 真實道路目標資料集，以有效標註像素的 D1 為主要評估指標。 |
| **MPI Sintel Stereo** | 合成動畫立體影像，每一幀有 Clean 和 Final 兩種渲染，共用同一份視差。共有 23 個序列、每個 pass 各 1,064 幀。 | 合成動畫目標資料集，兩個 pass 共用一個 selector，依序列切分並分開報告結果。 |

KITTI 用車載同步雙相機拍攝道路，官方圖可看到車頂相機與 LiDAR。Spring 與 RobustSpring 共用場景、相機與標註，下圖來源能直接看到同一幀在加入動態模糊前後的差異。  
[KITTI 官方採集車](assets/stereo-kitti-vehicle.png) · [KITTI 感測器說明](https://www.cvlibs.net/datasets/kitti/setup.php) · [Spring／RobustSpring 同幀對照圖](https://arxiv.org/pdf/2505.09368v1#page=4)

圖中 Sintel 的 Clean 和 Final 是同一時刻，Final 自帶的渲染效果在原始資料就存在。課程實驗另外對兩個 pass 加入相同配方的 Gaussian noise、impulse noise、Gaussian blur 和 JPEG。本文的「原生」表示沒有加這四種擾動，所以原生影像也包含 Final。兩張 Sintel 圖可用來解釋這個差別。  
[Spring 與 RobustSpring 官方資料頁](https://spring-benchmark.org/) · [KITTI 2015 Stereo 官方資料頁](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) · [MPI Sintel Stereo 官方資料頁](https://sintel.is.tue.mpg.de/stereo)

## 從 CroCo v2 到目標資料集

**CroCo v2 是跨視角補全的預訓練方法。** 模型遮住第一視角 90% 的影像區塊，並借助完整的第二視角重建遮住的內容。微調後的 **CroCo-Stereo** 將完整左右影像映射到 16 × 16 像素區塊的嵌入，各自經過權重共用的 24 層 ViT-L。12 層 Transformer 解碼器以自注意力混合左圖特徵，以左圖作查詢、右圖作鍵和值來執行交叉注意力。DPT 整合左圖的編碼特徵與多層解碼特徵，輸出逐像素視差。  
[Weinzaepfel 等人，CroCo v2，ICCV 2023，圖 5](https://openaccess.thecvf.com/content/ICCV2023/papers/Weinzaepfel_CroCo_v2_Improved_Cross-view_Completion_Pre-training_for_Stereo_Matching_and_ICCV_2023_paper.pdf#page=6)

![CroCo v2 預訓練與 CroCo-Stereo 推論架構。左右輸入由共用 ViT 編碼，再經跨視角解碼器、DPT 輸出左視角視差。](figures/stereo-croco-v2-architecture.png)

**基礎模型的限制。** CroCo v2 原論文指出，分塊推論遇到極大視差時，對應像素可能超出另一張影像的分塊。用同一組 Spring 微調權重在同一批測試影像直接匹配，加入噪聲、模糊或壓縮後，KITTI D1 由 **4.60%** 上升至 **25.25%**，Sintel Abs 由 **4.12 px** 上升至 **9.53 px**。  
[CroCo v2，第 5 節限制說明](https://openaccess.thecvf.com/content/ICCV2023/papers/Weinzaepfel_CroCo_v2_Improved_Cross-view_Completion_Pre-training_for_Stereo_Matching_and_ICCV_2023_paper.pdf#page=7) · [KITTI 保留測試](../runs/kitti/model/evaluation.json) · [Sintel 保留測試](../runs/sintel/model/evaluation.json)

**RoCo‑Spring 論文做的改進。** 選擇器接在固定的 CroCo-Stereo 輸入端，先為左右影像產生三對候選。P0 是原樣，P1 是 3×3 binomial 去噪，P2 是 unsharp sharpening（radius=2、percent=150）。同一個凍結編碼器的第 1 個區塊提供提案排序與效益預測的特徵，第 8 個區塊提供傷害預測的特徵。效益分數扣除傷害分數達門檻才採用提案，否則保留原樣。選定的影像對再進入完整 CroCo-Stereo 估視差。  
[CroCo‑StableBridge 原論文](paper.pdf) · [選擇器實作](../stablebridge/router.py) · [立體推論入口](../predict_stereo.py)

![選擇器架構。第 1、8 個 ViT 區塊的輸出各自彙整為每個候選 227 維的固定特徵，再送進寬度 128 的可訓練 MLP。門檻決策選定影像對，再做完整立體匹配。](figures/stereo-selector-architecture.png)

**目標資料集實驗。** 在 KITTI 與 Sintel 各自訓練選擇器與校準門檻，比較直接匹配、直接用 Spring 選擇器、從頭訓練、及從 Spring 微調。固定特徵模組與 CroCo-Stereo，用相同保留裁切比較前處理決策帶來的差異。兩個從頭訓練版本各有六個評分頭，對應 CroCo 第 1、8 層及三個種子 17、43、89，每個評分頭有 134,942 個可訓練參數。

## 原論文結果與三資料集對照

原論文在 Spring 上以 36 個場景做六折場景保留驗證。8,640 個受擾裁切涵蓋 20 種擾動、三個強度。凍結 CroCo 的 Abs 從 **2.724 降到 2.586 px（−5.08%）**，原生輸入維持 **0.684 px**。沿用論文在每一折配對總介入數的做法，我們用發行版快取重算：只使用 benefit 時，受擾且有介入的裁切中 **707／2,659（26.59%）** 變差。加上 harm check 時，這個數字是 **588／2,668（22.04%）**，差 **4.55 個百分點**。原論文的官方 **RbS 0.1456** 可作為整個提交系統的背景，但評估缺少同設定 CroCo-only 提交。  
[原論文 PDF，第 5 節](paper.pdf) · [論文的 Spring 案例圖](figures/example.png) · [原方法流程圖](figures/overview.png)

接著取三個資料集共同的四種擾動與強度 2，先算各裁切的 Abs，再讓每個裁切等權重，以各資料集自己的凍結 CroCo 為基準。Spring 使用原論文的六折保留預測，KITTI 與 Sintel 使用本專題從頭訓練的模型，在固定測試車程或序列評估。

| 共同子集 | 受擾裁切 | CroCo Abs | 加 selector | 相對下降 |
| --- | ---: | ---: | ---: | ---: |
| Spring | 576 | 3.132 px | 2.734 px | 12.70% |
| KITTI 2015 | 92 | 4.139 px | 4.125 px | 0.33% |
| MPI Sintel Stereo | 160 | 10.018 px | 7.858 px | 21.57% |

| 擾動類型 | Spring Abs 降幅 | KITTI Abs 降幅 | Sintel Abs 降幅 |
| --- | ---: | ---: | ---: |
| 高斯噪聲 | 20.0% | 0.0% | 9.7% |
| 脈衝噪聲 | **25.7%** | **2.0%** | **50.7%** |
| 高斯模糊 | 0.4% | 0.0% | 0.0% |
| JPEG 壓縮 | 2.0% | 0.0% | 0.0% |

三個資料集的最大改善都出現在脈衝噪聲。Spring 的 **5.08%** 和 **12.70%** 分別對應完整 20 種擾動和共同子集。下文的 KITTI／Sintel 主表使用有效像素加權。  
[共同子集數字與 Spring 重算](../runs/spring/target_comparison.json) · [長條圖備用版](figures/stereo-spring-target-comparison.png) · [重跑程式](../compare_stereo_spring.py)

## 資料、切分與可重現流程

KITTI 影像與標籤原先已在主機。本次另取得[官方 MPI Sintel Stereo archive](https://sintel.is.tue.mpg.de/stereo)（2,612,604,481 bytes）、[作者發行的 weights.zip](https://drive.google.com/file/d/1XDp8a5N77kJrabzSdFfXm33w1WJyCLFK/view) 與[官方 KITTI devkit drive mapping](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)，並完成檔案完整性檢查。本文訓練與評分均使用落地後的本機資料。實際執行環境為 Python 3.12.16、PyTorch 2.9.1+cu128；與原專案 README 的發行環境不同。GPU 用於 CroCo 特徵／三動作 supervision 與部署推論，選擇器使用 CPU 訓練。

| 項目 | KITTI 2015 | Sintel Stereo |
| --- | --- | --- |
| 分組單位 | KITTI raw drive | named sequence，clean/final 同組 |
| 訓練／校準／測試組數 | 17／6／6 | 13／5／5 |
| 原始準備影像對 | 142 組可對應 drive 的影像 | 184 組 rendering pairs；23 sequences × 4 frames × 2 passes |
| 訓練／校準／測試 rows | 370／225／115 | 520／200／200 |
| 測試未加擾動／擾動 rows | 23／92 | 40／160 |
| 已輸出保留影像清單 | 23 pairs | 406 rendered pairs（全部保留 sequence frames） |

每個 row 是一個影像對在一個條件下的左視角中心裁切，大小 352×704，保留原始像素尺度。每張影像包含未加擾動及 severity 2 的 Gaussian noise、impulse noise、Gaussian blur、JPEG 四種條件。Sintel 僅抽每個 sequence 均勻分布的四個 frame 做主實驗；同一實體 frame 的 clean/final 不可視為獨立 sequence。406 筆清單不是本次全部已評分影像：主測試實際為 20 個實體 frame、兩種 pass、五種輸入條件。

KITTI 使用 disp_occ_0 的非零標籤。Sintel 視差解碼為 R×4+G/64+B/16384，排除官方 occlusion 與 out-of-frame mask。本文主表以有效像素數加權，不混用 crop 平均。KITTI D1 指誤差同時大於 3 px 與真值 5% 的像素比例；Sintel 主指標為絕對視差誤差 Abs，另列 >1 px 比例。未加擾動的「原生輸入」包含 Sintel 的 final pass，不等同 rendering pass 名稱 clean。

主流程為 `prepare_stereo.py → adapt_stereo.py`。兩個獨立目標版本均從頭初始化選擇器，80 epochs、width 128、batch size 512、AdamW learning rate 0.001、weight decay 0.001、cosine decay、gradient clipping 5。split seed 為 17；門檻只由 calibration 組決定（KITTI 0.693421，Sintel 0.602728）。測試組未用於選門檻或挑模型。

### 選擇器訓練標籤與損失函數

先用凍結的 CroCo-Stereo 對原樣、去噪、銳化各做一次推論。對兩個前處理候選分別算 `g = Abs(原樣) − Abs(候選)`。回歸目標為 `u = clip(g ÷ max(Abs(原樣), 0.00001), −1, 1)`。改善、惡化、嚴重惡化的正樣本條件依序是 `g > 0.001 px`、`g < −0.001 px`、`g < −0.05 px`。

| 損失項 | 權重 | 作用 |
| --- | ---: | --- |
| Smooth L1（β = 0.02） | 2.00 | 回歸相對改善量。 |
| 第 10 百分位數的 pinball loss | 0.75 | 學保守的改善估計，推論時用於排序候選。 |
| 改善、惡化、嚴重惡化的 BCEWithLogits | 0.75／0.75／1.00 | 分別學三個二元標籤，正類權重由訓練資料估計。 |
| 成對排序 | 1.00 | 懲罰去噪與銳化的預測順序和實際改善順序相反。 |
| 分位數順序約束 | 0.25 | 懲罰第 10 百分位數高於中心估計。 |

### 訓練設定與門檻校準

從頭訓練沿用 Spring 的網路寬度、loss 和訓練設定。微調由對應的 Spring 評分頭開始，初始學習率降至 0.0001，訓練 20 epochs；其餘最佳化設定相同。兩套各以固定訓練設定執行，實驗未對學習率、輪數或 loss 係數做網格搜尋。

決策門檻使用獨立校準組搜尋。從觀察到的決策分數取最多 400 個候選門檻，另加入永遠保留原樣的設定。在未加擾動的 Abs 增幅不超過 0.2%、各擾動大類的 Abs 總量不增加、各校準車程或場景的受擾 Abs 增幅不超過 0.5% 的條件下，優先最大化受擾樣本的 Abs 改善總量。相同總改善再依擾動的平均相對改善、較少惡化次數、較少前處理次數排序。KITTI 主結果用 D1，主實驗的訓練與門檻校準以 Abs 為依據。  
[損失函數實作](../stablebridge/optimization.py) · [訓練設定與校準實作](../stablebridge/stereo_experiment.py) · [KITTI 微調紀錄](../runs/kitti/transfer/model.json) · [Sintel 微調紀錄](../runs/sintel/transfer/model.json)

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python adapt_stereo.py --dataset kitti2015 --data runs/kitti/features.npz --spring-bundle weights/model.json --output runs/kitti/model --device cpu --epochs 80
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python adapt_stereo.py --dataset sintel --data runs/sintel/features.npz --spring-bundle weights/model.json --output runs/sintel/model --device cpu --epochs 80
```

以上是已完成命令；重新執行時應使用新的 output 目錄。完整分組、checkpoint 與 feature archive SHA-256、六個 head 的 SHA-256 都保存在各模型的 JSON 檔案。

## 訓練前後測試結果

「原版 Spring」表示不再訓練、直接使用發行版 Spring heads 與門檻的 zero-shot 路由；「目標訓練」在下文機制分析均指本次從頭初始化的 80-epoch 主實驗，warm-start 另明確標示。所有列皆使用完全相同的保留測試 rows。

| 資料／輸入 | 指標 | 凍結 CroCo | 原版 Spring | 從頭訓練 80ep | warm-start 20ep |
| --- | --- | ---: | ---: | ---: | ---: |
| KITTI 原生 | D1 (%) | 4.5958 | 4.4307 | 4.5958 | 4.4307 |
| KITTI 擾動 | D1 (%) | 25.2484 | **22.8396** | 24.9545 | 23.0745 |
| KITTI 擾動 | Abs (px) | 4.2987 | 4.1180 | 4.2832 | **4.0696** |
| Sintel 原生 | Abs (px) | 4.1229 | **3.7146** | 4.1229 | 4.1229 |
| Sintel 擾動 | Abs (px) | 9.5306 | 8.3073 | **7.5120** | 9.1930 |
| Sintel 擾動 | >1 px (%) | 56.5665 | **53.5950** | 55.4173 | 55.4463 |

KITTI 目標版本相對 CroCo 的 D1 降幅為 1.16%，但不及原版 Spring；Sintel 目標版本相對 CroCo 的 Abs 降幅為 21.18%，也優於原版 Spring 的 12.84%。Sintel >1 px 比例則仍是 Spring 較佳，顯示「降低大型錯誤」與「改善更多像素的小誤差」不是同一件事，不能只憑單一指標宣稱全面領先。

| Sintel pass／輸入 | CroCo Abs | 目標 Abs | 相對下降 |
| --- | ---: | ---: | ---: |
| clean／原生 | 3.5770 | 3.5770 | 0% |
| final／原生 | 4.6688 | 4.6688 | 0% |
| clean／擾動 | 8.4769 | 6.7828 | 19.98% |
| final／擾動 | 10.5843 | 8.2413 | 22.14% |

以測試群組做 20,000 次 paired cluster bootstrap，固定模型、門檻、動作，只重新抽樣六個 KITTI drives 或五個 Sintel sequences：KITTI 目標 D1 差值為 −0.2939 個百分點，95% 區間 [−0.9297, −0.0294]；Sintel 目標 Abs 差值為 −2.0186 px，區間 [−4.5821, −0.2592]。這是給定此次模型與小型測試組的條件區間，不包含重訓變異，也不代表官方 benchmark 信賴區間。原版 Spring 的相應區間是 KITTI [−3.2726, −1.0545] 個百分點與 Sintel [−2.1663, −0.3561] px。

## Spring warm-start 探索性對照

在看到第一次 KITTI 保留測試比較後，另加入 Spring warm-start 選擇器訓練，以六個對應 Spring head 初始化，再固定訓練 20 epochs、AdamW learning rate 0.0001，其餘凍結與分組協定相同。因此這是看過首輪測試結果後提出的探索性對照，不能視為完全預先註冊的獨立驗證。它同時改變初始化、epochs 與 learning rate，差異不能完全歸因於初始化。兩個 recipe 各自用 calibration 分組校準，warm-start 門檻為 KITTI 0.724025、Sintel 0.753630。


前述主表一律使用有效像素加權。warm-start KITTI 擾動 D1 相對 CroCo 下降 8.61%，優於從頭訓練，但仍不及原版 Spring；Sintel Abs 只下降 3.54%，不及從頭訓練及原版 Spring。因此沒有單一重新訓練配方同時贏過所有對照。warm-start KITTI 擾動動作為 [39,39,14]，介入 53 筆中 12 筆受害；Sintel 為 [122,38,0]，介入 38 筆中 1 筆受害。這些傷害率按裁切 Abs 增加超過 0.001 px 判定，不能等同 D1 的逐筆傷害率。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python adapt_stereo.py --dataset kitti2015 --data runs/kitti/features.npz --spring-bundle weights/model.json --init-spring weights/model.json --output runs/kitti/transfer --device cpu --epochs 20
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python adapt_stereo.py --dataset sintel --data runs/sintel/features.npz --spring-bundle weights/model.json --init-spring weights/model.json --output runs/sintel/transfer --device cpu --epochs 20
```

第二配方保存於 [KITTI transfer](../runs/kitti/transfer/evaluation.json) 與 [Sintel transfer](../runs/sintel/transfer/evaluation.json)，各有獨立 `model.json`、六個 heads、校準門檻及 held-out decisions；primary 的 `runs/*/model/` 不被覆寫。所有六個輸出 head 已重新載入，驗證 hash 與融合預測／動作一致。

## 哪些情況改善，哪些沒有

在強度 2 的相同保留裁切上，warm-start 在 KITTI 較常處理兩類噪聲。Sintel 從頭訓練的改善主要集中於脈衝噪聲。每項皆依有效像素加權。 [從頭訓練與微調的分擾動圖](figures/kitti-sintel-treatment-gains.png)

| 資料／擾動 | CroCo Abs → 目標 Abs (px) | 目標動作（原樣／去噪／銳化） |
| --- | --- | --- |
| KITTI Gaussian blur | 2.0778 → 2.0778 | 23／0／0 |
| KITTI Gaussian noise | 1.8369 → 1.8369 | 23／0／0 |
| KITTI impulse noise | 2.7403 → 2.6782 | 19／4／0 |
| KITTI JPEG | 10.5398 → 10.5398 | 23／0／0 |
| Sintel Gaussian blur | 4.0384 → 4.0384 | 40／0／0 |
| Sintel Gaussian noise | 5.6419 → 5.1041 | 35／5／0 |
| Sintel impulse noise | 14.9496 → 7.4131 | 3／37／0 |
| Sintel JPEG | 13.4925 → 13.4925 | 40／0／0 |

KITTI 的改善完全來自四個 impulse-noise 裁切：D1 在該條件由 26.517% 降為 25.341%。Sintel 最主要增益也來自 impulse noise（Abs 約減半），其次 Gaussian noise；blur 與 JPEG 沒有任何介入，雖然 JPEG 仍是高誤差來源。這說明現有 action grammar 與安全門檻的能力有明確範圍。

Sintel 五個 sequence 的擾動 Abs 都下降：ambush_4 11.4936→8.5771、ambush_5 4.5980→4.1971、ambush_6 5.6217→5.2717、ambush_7 26.9099→19.9318、sleeping_2 1.4335→1.3241 px。最大絕對改善來自原本誤差最高的 ambush_7。KITTI 僅在 drives 0013、0029、0070 有介入，其餘三組不變。sequence 彙總只定位「在哪個場景」，不能單憑名稱斷言是物體邊界、遠景或材質造成。

## 為何會有這些結果

直接觀察到的機制是目標選擇器大量保留原樣，只使用去噪，完全沒有選銳化。KITTI 擾動只改 4/92，四筆均改善；Sintel 改 42/160，其中 39 筆改善、3 筆變差（changed 中傷害率 7.14%）。原版 Spring 則分別改 70/92 與 140/160，傷害率為 28.57% 與 25%。兩個目標版本的原生輸入均完全不改；Spring 在 Sintel 原生輸入改 10/40，六筆變差，雖然整體平均仍改善。這是安全性與平均效能的實際取捨。

將每張裁切的三動作真值拿來挑最小 Abs，只作診斷的 oracle：KITTI 擾動可達 3.7464 px，相較 CroCo 的可改善空間為 0.5524 px，目標版本只取得約 2.8%；Sintel oracle 為 5.6747 px，可改善空間為 3.8559 px，目標取得約 52.4%。故 KITTI 的瓶頸不只是三種處理缺乏作用，還包含選擇器／門檻未捕捉已有機會。此 oracle 使用測試真值，絕不可作部署策略。

所有輸入一律去噪可得到 KITTI 3.8442、Sintel 6.2759 px，比目標路由的擾動平均更低，但會傷害 KITTI 原生 21/23、Sintel 原生 21/40 個裁切。這解釋了為何只追求擾動平均會選到不同的政策。所有輸入銳化則讓擾動 Abs 升至 KITTI 4.9425、Sintel 11.8457 px。

合理的影像機制假說是 binomial 濾波能壓抑 impulse／Gaussian 高頻噪聲，協助凍結 matcher 恢復對應；相反，銳化可能放大噪聲與紋理偽影。這與條件統計一致，下節空間分析進一步定位誤差，但仍沒有以干預實驗證明物體邊界的因果機制。KITTI 的校準門檻高且介入極少，可描述為校準後保守；不能以此單一實驗確定其成因是資料量、域落差或最佳化失敗。

## 實際空間誤差分析

另外重新執行主實驗所有保留測試 row 的 CroCo 原樣與目標輸出，逐 row 比對 Abs、>1 px、D1 與 cache 一致。分析區域定義為原始解析度 GT 中，對任一有效四鄰像素的視差差異大於 2 px，先定義再中心裁切，不做邊界膨脹。這是視差跳變區域，不是人工物體輪廓標註。

| Sintel 擾動區域 | 有效像素觀測數 | CroCo Abs → 目標 Abs (px) | D1 (%) |
| --- | ---: | --- | --- |
| GT 視差跳變 | 513,512（1.463%） | 13.2513 → 10.8464 | 43.2560 → 40.1175 |
| 其他有效像素 | 34,580,608 | 9.4753 → 7.4625 | 26.0562 → 23.9457 |

Sintel 跳變區及其餘有效像素均改善，跳變區每像素 Abs 絕對下降較大，但其餘區域約佔 98.5% 觀測，總誤差下降主要仍由其餘像素貢獻。不能據此聲稱方法專門改善邊界。其他有效像素也包含沒有有效鄰居的像素，不能直接稱為物體內部。像素觀測數包含各擾動與 rendering pass 的重複評分。

KITTI 的這批保留標籤依上述有效四鄰、>2 px 定義沒有任何跳變像素，對應指標保存為 null。因此目前無法在 KITTI 做這個定義下的跳變區對照。完整數值與定義見 [KITTI 空間分析](../runs/kitti/spatial.json)、[Sintel 空間分析](../runs/sintel/spatial.json) 及[重跑程式](../spatial_stereo.py)。

## 補充實驗一：在相同介入率下比較 harm check

使用相同的已訓練 heads 與候選處理。第一種規則用 benefit 排序，第二種用 benefit 減 harm 排序。圖中的每個橫軸位置各取相同數目的受擾測試裁切。介入指採用去噪或銳化，傷害指該裁切的 Abs 增加超過 0.001 px。

![KITTI 與 Sintel 的等介入率結果，比較主要誤差及修改後變差的比例](figures/stereo-harm-coverage.png)

| 受擾測試 | 兩者的介入數 | 只看 benefit | benefit 減 harm | 兩者各自變差的裁切數 |
| --- | ---: | ---: | ---: | ---: |
| KITTI，D1 | 4／92 | 25.0163% | 24.9545% | 0／4 |
| Sintel，Abs | 42／160 | 7.5394 px | 7.5120 px | 3／42 |

在與現有 selector 相同的介入數下，兩個規則的平均誤差差距很小，變差的裁切數也相同。這個比較只診斷測試排名。為了比較可部署的決策，另外在校準組用原本的 Abs 限制各自選固定門檻，才到測試組評估。KITTI 的 benefit-only 介入 2 筆、D1 為 25.1083%，原規則介入 4 筆、D1 為 24.9545%。Sintel 的 benefit-only 介入 66 筆、Abs 為 7.3637 px，原規則介入 42 筆、Abs 為 7.5120 px。兩者在 Sintel 都有 3 筆受擾裁切變差，且兩個資料集的原生裁切均未介入。這些數據顯示，這次跨資料集的改善可以來自前處理選擇，尚未觀察到 harm check 單獨降低等介入率的傷害數。  
[KITTI 完整消融數據](../runs/kitti/evidence/gate.json) · [Sintel 完整消融數據](../runs/sintel/evidence/gate.json)

### KITTI 改用 D1 校準

保留原 selector、候選處理以及對原生輸入、各擾動家族和各車程的 Abs 限制，只將校準目標由平均 Abs 改為有效像素加權 D1。兩個目標在同一批校準車程都選到門檻 **0.693421**，測試決策也完全相同。受擾 D1 為 **24.9545%**，原生 D1 為 **4.5958%**。在這組候選、限制和已訓練的分數下，調整門檻目標沒有增加效益。

以測試真值事後為每個裁切挑 D1 最低的候選，得到 **21.6503%**。這組診斷顯示，現有候選可提供比目前決策更多的改善空間。由於這個數字使用測試真值，它只能呈現候選的能力上限。  
[KITTI D1 校準與三候選診斷](../runs/kitti/evidence/gate.json)

## 補充實驗二：未見過的擾動強度

保留原訓練權重與各自的門檻，在同一批保留裁切用強度 1 和 3 補測四種擾動。KITTI 各強度 92 筆，Sintel 各強度 160 筆，共新增 **504 筆受擾評分**。強度 2 是原訓練與校準的配方，下表的強度 2 成績仍來自原先保留的車程與序列。三個強度的影像對、擾動類型與有效像素數已逐一核對。另用正式推論入口重跑兩個強度 3 的去噪案例，KITTI 000018_10 的脈衝噪聲與 Sintel Clean 的 ambush_4 第 0005 幀高斯噪聲，其動作、Abs、D1 和 >1 px 比例均與評分封存檔一致。

![固定權重與門檻後，四種方法在擾動強度一到三的測試結果](figures/stereo-severity.png)

| 資料集／擾動強度 | 凍結 CroCo | 原版 Spring | 目標從頭訓練 | Spring 微調 |
| --- | ---: | ---: | ---: | ---: |
| KITTI D1，1 | 10.85% | 9.45% | 10.85% | **9.43%** |
| KITTI D1，2 | 25.25% | **22.84%** | 24.95% | 23.07% |
| KITTI D1，3 | 35.59% | 32.27% | 34.20% | **32.13%** |
| Sintel Abs，1 | 6.286 px | **5.243 px** | 6.277 px | 6.082 px |
| Sintel Abs，2 | 9.531 px | 8.307 px | **7.512 px** | 9.193 px |
| Sintel Abs，3 | 12.591 px | 12.321 px | **11.090 px** | 12.364 px |

KITTI 從頭訓練版在強度 1 完全保留原樣，強度 3 的 D1 則降低 **1.39 個百分點**，主要來自脈衝噪聲。Sintel 從頭訓練版在強度 1 只降低 **0.009 px**，依序列重抽樣的 95% 區間橫跨零。強度 3 降低 **1.501 px（11.92%）**，兩個渲染 pass 都約下降 1.50 px。這批局部測試支持 selector 在較重噪聲下仍有效，輕度擾動的表現則依賴 selector 的訓練配方。  
[KITTI 分強度原始數據](../runs/kitti/evidence/severity_summary.json) · [Sintel 分強度原始數據](../runs/sintel/evidence/severity_summary.json)

![依擾動類型和強度拆解，圖上正值代表從頭訓練版降低誤差](figures/stereo-condition-severity.png)

熱圖以各資料集自己的指標顯示改善。KITTI 的強脈衝噪聲 D1 降 **5.56 個百分點**。Sintel 的脈衝噪聲在強度 2、3 分別降低 **7.54、5.05 px**。兩個從頭訓練的模型對 Gaussian blur 和 JPEG 的決策全部是保留原樣。能辨識弱噪聲、改善壓縮或模糊的處理方法，仍是後續可以驗證的方向。

![兩個相同脈衝噪聲強度的裁切，由原版凍結 CroCo 到加 selector 後的誤差圖](figures/sintel-impulse-noise-cases-web.webp)

兩個裁切都選擇去噪，且分數都略高於 Sintel 門檻 0.603。改善案的分數為 0.630，Abs 由 **5.52 降至 4.49 px**。惡化案的分數略高，為 0.634，Abs 由 **12.83 升至 39.75 px**。這兩個案例說明，單純抬高同一個門檻不能同時保留此改善案並排除較高分的失敗案。圖中改善案取自脈衝噪聲變好的去噪案例中位數，惡化案則是這類條件下的最大失敗，兩張圖供解釋具體錯誤使用。

## 全圖抽樣驗證

每個保留車程或序列先按已評分幀的檔名排序，再固定取中間一幀。KITTI 的 6 個車程得到 6 組影像，Sintel 的 5 個序列得到 10 組影像（同一幀的 Clean 與 Final 都保留）。每組評估原生輸入及強度 2 的四種擾動，共 **80 筆**。使用先前從頭訓練的 selector 與原門檻。全圖先以中心與四象限的裁切投票，再用同一個凍結 CroCo、90% 重疊的原版分塊合併推論。每一列都在自己的評分範圍用相同有效像素，比較直接推論與加 selector 的差異。

| 受擾資料 | 評分範圍 | 直接用 CroCo | 加 selector | 誤差下降 | 介入數 |
| --- | --- | ---: | ---: | ---: | ---: |
| KITTI D1 | 中心裁切 | 29.078% | 28.886% | 0.192 個百分點 | 1／24 |
| KITTI D1 | 全圖 | 30.228% | 29.988% | 0.241 個百分點 | 1／24 |
| Sintel Abs | 中心裁切 | 7.357 px | 5.427 px | 1.930 px | 9／40 |
| Sintel Abs | 全圖 | 10.382 px | 7.699 px | 2.683 px | 9／40 |

這批影像的中心裁切決策與全圖投票動作逐筆相同。兩個資料集全圖的改善都來自脈衝噪聲，原生輸入全數保留。Sintel 全圖的脈衝噪聲 Abs 從 **18.14 降到 7.40 px**。這張表顯示改善可出現在抽樣的全圖輸出。中心裁切和全圖使用不同的評分範圍與推論方式，表內的差值應各自跟同一列的直接 CroCo 比較。  
[KITTI 全圖結果與投票](../runs/kitti/full_frame/results.json) · [Sintel 全圖結果與投票](../runs/sintel/full_frame/results.json)

## 部署驗證與產物

已實際呼叫 `predict_stereo.py` 對保留 Sintel `clean/ambush_4/frame_0005` 輸出 352×704 float32 左視角視差，動作為 identity、crop 座標 [160,42,864,394]。216,793 個有效像素的 Abs 為 14.293129442323 px，與 feature cache 的 14.293129442354 px 相差約 3.05×10⁻¹¹，證實部署路由、裁切與離線評分一致。KITTI 亦有獨立部署輸出於 `runs/kitti/example/`。

- [KITTI 模型與主測試](../runs/kitti/model/evaluation.json)、[Sintel 模型與主測試](../runs/sintel/model/evaluation.json)
- [KITTI 數值拆解與 bootstrap](../runs/kitti/breakdown.json)、[Sintel 數值拆解與 bootstrap](../runs/sintel/breakdown.json)
- [Sintel 部署比對](../runs/sintel/deployment_check/verification.json)
- [KITTI 保留 pairs](../runs/kitti/test_pairs.csv)、[Sintel 保留 pairs](../runs/sintel/test_pairs.csv)
- [離線拆解程式](../analyze_stereo.py)、[訓練入口](../adapt_stereo.py)、[資料準備入口](../prepare_stereo.py)

課程主實驗以和訓練時相同的擾動設定，在獨立的測試車程或序列評估四種人工擾動。補充實驗把擾動調輕或調重再次測試。全圖取每組一幀，沿用主實驗的擾動設定。完整序列、真實天候及官方隱藏測試集均屬於其他評估範圍。

整合驗證執行 `python -m pytest -q`，共 36 項通過。

## 15 分鐘口頭報告

本機另有可編輯 PowerPoint、逐頁講者備註與 PDF 預覽，因檔案大小未納入此分支。

以 13 分半簡報、1 分半問答為安排。資料集有兩頁，模型架構、選擇器、loss 和訓練設定各用一頁。

| 時間 | 投影片 | 要傳達的內容 |
| --- | --- | --- |
| 0:00–0:15 | 1. 封面 | 提出影像出現噪聲時，何時值得先處理影像的問題。 |
| 0:15–0:30 | 2. 目錄 | 簡介問題、實驗與結果三部分。 |
| 0:30–1:15 | 3. 立體匹配在找左右圖的同一點 | 用左右圖的位置算出 20 px 視差，再看輸出的視差圖。 |
| 1:15–2:15 | 4. 怎麼知道視差估得準不準？ | 先定義 Abs 與 D1，再用相同兩個像素代入。 |
| 2:15–2:55 | 5. RoCo‑Spring 把擾動放進評估 | 說明 workshop 的場景與官方排名採用的 RbS。 |
| 2:55–3:45 | 6. KITTI 2015 | 用官方採集車照片接到左右相機影像、車程分組和 D1。 |
| 3:45–4:40 | 7. Spring 與 Sintel | 對照 Spring 同幀受擾前後，以及 Sintel Clean／Final 兩種渲染。 |
| 4:40–5:40 | 8. CroCo v2 到 CroCo-Stereo | 介紹遮罩重建、共享 ViT-L、交叉注意力和 DPT。 |
| 5:40–6:40 | 9. 前處理選擇器 | 說明候選影像與評分特徵的兩條路徑、各資料集重訓的 MLP。 |
| 6:40–7:50 | 10. 選擇器的 Loss | 從候選相對於原樣的 Abs 改善量，說明回歸、分類與排序。 |
| 7:50–9:05 | 11. 訓練超參數與決策門檻 | 比較兩套訓練設定，講清楚獨立校準資料如何選門檻。 |
| 9:05–10:40 | 12. 重訓的收益依資料集而異 | 讀出相同基礎模型下，兩個資料集最好的選擇器與降幅。 |
| 10:40–11:25 | 13. 脈衝噪聲是主要改善來源 | 比較共同擾動的 Abs 降幅。 |
| 11:25–12:40 | 14. 同樣去噪，結果相反 | 用共同色階讀出一個改善與一個惡化案例。 |
| 12:40–13:30 | 15. 去噪有幫助，關鍵在於何時介入 | 收束核心發現和適用的評估範圍。 |
| 13:30–15:00 | 問答 | 備用頁補資料分組、惡化預測、擾動程度、全圖、完整 loss 和校準限制。 |

補充實驗的重跑入口如下。若只需重現圖表，可直接使用現有的評分封存檔。

```bash
python evaluate_stereo_severity.py --run runs/kitti --root ../data/kitti2015 --device cuda:0
python evaluate_stereo_severity.py --run runs/sintel --root ../data/sintel-stereo --device cuda:0
python analyze_stereo_evidence.py runs/kitti runs/sintel
python evaluate_stereo_full.py --run runs/kitti --root ../data/kitti2015 --device cuda:0
python evaluate_stereo_full.py --run runs/sintel --root ../data/sintel-stereo --device cuda:0
python tools/plot_stereo_evidence.py
```
