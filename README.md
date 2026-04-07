
# green-mlops-demo（日本語）

「AIを速くする仕事をしながら、地球が気になってしまった：Green AI、そしてGreen MLOps」シリーズで紹介したGreen MLOpsの再現可能なベンチマークコードです。

PyTorch FX量子化と [CodeCarbon](https://github.com/mlco2/codecarbon) を使って、FP32/INT8モデルのエネルギー消費量とCO2排出量を実測します。

English ver. of this document is [here](./docs/README.en.md).
---

## 記事シリーズ（Qiita）

| # | タイトル | リンク |
|---|---|---|
| 1 | MLモデルの環境負荷を計測する：CodeCarbon完全入門 | [Qiita](https://qiita.com/) *(公開予定)* |
| 2 | 2027年、あなたのMLシステムはCO2を開示できますか？ | [Qiita](https://qiita.com/) *(公開予定)* |
| 3 | 量子化は省エネ技術でもあった：PyTorch FX + CodeCarbonでFP32/INT8のCO2を実測する | [Qiita](https://qiita.com/) *(公開予定)* |
| 4 | FP32/INT8の差が年間XXX kgになる：SCI指標とMLflowで作るGreen MLOpsレポート | [Qiita](https://qiita.com/) *(公開予定)* |

---

## このコードでできること

- torchvisionのResNet18（ImageNet学習済み）を使用
- PyTorch FX静的INT8量子化を適用（fbgemm、CPU推論）
- ONNX Runtimeによる静的INT8量子化も選択可能
- CodeCarbonで推論1回あたりのエネルギー（Wh）とCO2（gCO2）を計測
- 本番スケールに換算してSCI（Software Carbon Intensity）を算出
- MLflowへの指標ロギングも対応

---

## セットアップ

```bash
pip install -r requirements.txt
```

Python 3.11以上推奨。GPU使用時はDockerの`--gpus all`オプションを参照。

---

## 実行方法

### PyTorch FXベンチマーク

```bash
python run_benchmark.py
python run_benchmark.py --n-samples 512 --batch-size 64
python run_benchmark.py --mlflow --experiment-name my-experiment
python run_benchmark.py --output-json results/results.json
```

### ONNX Runtimeベンチマーク

```bash
python run_onnx_benchmark.py
python run_onnx_benchmark.py --output-json results/results_ort.json
```

### スケールレポート

```bash
python run_report.py --input-json results/results.json
```

---

## Dockerでの実行

```bash
docker build -t green-mlops .

# PyTorch FXベンチマーク
docker run --rm -v $(pwd)/results:/app/results green-mlops \
    run_benchmark.py --output-json results/results.json

# MLflow記録あり（mlrunsをホストにマウントして永続化）
docker run --rm \
    -v $(pwd)/results:/app/results \
    -v $(pwd)/mlruns:/app/mlruns \
    green-mlops run_benchmark.py --output-json results/results.json --mlflow

# スケールレポート
docker run --rm -v $(pwd)/results:/app/results green-mlops \
    run_report.py --input-json results/results.json

# GPU対応（pynvmlによる電力計測）
docker run --rm --gpus all -v $(pwd)/results:/app/results green-mlops \
    run_benchmark.py --output-json results/results.json
```

**MLflow UIをDockerで起動する場合の注意**

DockerfileのENTRYPOINTが `["python"]` のため、`mlflow ui` をそのまま渡すと `python mlflow ui` として解釈されてしまいます。`--entrypoint` で上書きしてください：
```bash
docker run --rm \
    --entrypoint mlflow \
    -v $(pwd)/mlruns:/app/mlruns \
    -p 5000:5000 \
    green-mlops ui --host 0.0.0.0
    # http://localhost:5000 でUIが開く
```
---

## グリッド炭素強度

| 地域 | kgCO2/kWh | 出典 |
|---|---|---|
| 日本（JPN） | 0.430 | IEA / RITE 2023年平均 |
| eu-north-1（ストックホルム） | 0.008 | AWSリージョン推定値（水力＋風力） |

炭素強度は時間帯・季節によって変動します。
M（ハードウェア体化炭素）はSCI計算から除外しています（SCI値は過小推定になります）。

---

## License
MIT
