# Short-term 5G Throughput Prediction with Machine Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BaaliHabiba/madre-5g-throughput-prediction/blob/main/MADRE_5G_throughput.ipynb)

MADRE project, Sorbonne Université, 2026/2027
**Habiba BAALI, Inasse AMIRA**

## Research question

Using only the last measurements of a real 5G connection (one per second), can we predict the throughput of the next seconds better than the simple rule "the next value is the same as the last one"?

We also study:
- how the result changes when we predict 1, 3, 5 or 10 seconds ahead,
- the difference between a static user and a user in a car,
- whether radio metrics (RSRP, RSRQ, SNR, CQI) improve the prediction.

## Main results

| Result | Static | Driving |
|---|---|---|
| 1 s ahead: Random Forest vs. last value (MAE) | 20.0 vs. 23.8 Mbps (−16%) | 9.1 vs. 9.2 Mbps (not significant) |
| 5 s ahead: Random Forest vs. last value (MAE) | 37.1 vs. 64.1 Mbps (−42%) | 19.1 vs. 24.3 Mbps (−21%) |
| Adding radio metrics | no improvement | no improvement |
| Test on unseen recordings, 5 s ahead | RF better on 5 of 5 (−38%) | RF better on 12 of 15 (−23%) |

- Machine learning is useful when predicting a **few seconds ahead**. One second ahead, repeating the last value is almost as good, especially in a car.
- Tree models (Random Forest, Gradient Boosting) give the best results; an LSTM does not beat them on this dataset.
- The throughput history is enough: radio metrics do not help short-term prediction.

![Prediction error vs. horizon](figures/fig3_horizon.png)

## Dataset

We use the 5G dataset of Raca et al., recorded on a commercial Irish 5G network with the Android app G-NetTrack Pro (November 2019 – February 2020).

- Source: https://github.com/uccmisl/5Gdataset (file `5G-production-dataset.zip`)
- Used: the 21 **Download** traces (5 static, 16 driving, about 43,000 one-second samples). The 62 Netflix and Amazon Prime traces are not used, because the video player's on/off behaviour also affects the throughput.
- The notebook downloads the dataset automatically; nothing has to be uploaded.

**Preprocessing:**
1. Convert `DL_bitrate` from kbps to Mbps.
2. Add `is5G` (1 if `NetworkMode` is 5G).
3. Convert missing radio values (`-`) to NaN and fill them with the previous value.
4. Drop the remaining empty rows.

## Method

1. **Sliding window:** the last W = 10 throughput values are used to predict the value h seconds later. Windows never cross two recordings.
2. **Train/test split in time:** in each recording, the first 70% is used for training and the last 30% for testing, to avoid data leakage.
3. **Models:**
   - baselines: last value, moving average;
   - Ridge regression, Random Forest, Gradient Boosting, MLP (scikit-learn);
   - LSTM (PyTorch).
4. **Normalization:** `StandardScaler` fitted on the training data only (Ridge, MLP, LSTM). Tree models need none.
5. **Metrics:** MAE, RMSE, R², and a 95% confidence interval with a block bootstrap (60 s blocks, 5,000 resamples).
6. **Robustness:** different window sizes and horizons, and a leave-one-trace-out test (train on all recordings except one, test on that unseen recording).

## How to run

**Google Colab (recommended):** click the "Open in Colab" badge above, then **Runtime → Run all**.

**On your own computer:**
```bash
git clone https://github.com/BaaliHabiba/madre-5g-throughput-prediction.git
cd madre-5g-throughput-prediction
pip install -r requirements.txt
jupyter notebook MADRE_5G_throughput.ipynb
```
`git` and `unzip` must be installed: the first cell uses them to download the dataset. The last cell saves all results in `results.csv`.

## Repository content

| File | Content |
|---|---|
| `MADRE_5G_throughput.ipynb` | Complete project: data loading, analysis, 6 experiments, conclusions |
| `requirements.txt` | Python libraries needed |
| `figures/` | Main figures |
| `report/` | 3-page report, LaTeX source in the IEEE conference template (compile on Overleaf) |

## References

1. D. Raca, D. Leahy, C. J. Sreenan, J. J. Quinlan, "Beyond Throughput: The Next Generation – A 5G Dataset with Channel and Context Metrics", ACM MMSys 2020, pp. 303–308. https://doi.org/10.1145/3339825.3394938
2. A. Biernacki, "Throughput Prediction of 5G Network Based on Trace Similarity for Adaptive Video", Applied Sciences 14(5), 1962, 2024. https://doi.org/10.3390/app14051962
3. A. Biernacki, "Improving Streaming Video with Deep Learning-Based Network Throughput Prediction", Applied Sciences 12(20), 10274, 2022.
