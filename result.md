PS D:\HCI-lab\MSA\Spiking-Wavelet-Transformer> C:\Users\Admin\anaconda3\envs\isl_env\python.exe train_memristor_snn.py --save results_snn.csv

==============================================================
  Fashion-MNIST SNN — Memristor Weight Quantization
  Device      : cuda
  Architecture: 784 → 800 → 10  (T=16 steps)
  Epochs      : 50  LR: 0.001 → 1e-06
  Batch       : 256   Target acc: 90%
==============================================================

Loading memristor data...
  Memristor file : ALL potentiation and depression data-NMC.xlsx
  Columns        : ['S/No.', 'Potentiation', 'Depression']
  Potentiation   : 'Potentiation'  1000 pts  [-7.706e-09, 0.0003]
  Depression     : 'Depression'  1000 pts  [1.56e-06, 0.000273]
  Clipping 72 negative values (measurement noise floor)
  G_off (GOFF)   : 1.5600e-06 S  (1.560 µS)
  G_on  (GON)    : 3.0000e-04 S  (300.000 µS)
  Dynamic range  : 192.3×
  Unique levels  : 1914
  Quantization   : measured P/D curve  (16 levels)
  Levels: 16  range [3.277e-09, 0.0003]

Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-images-idx3-ubyte.gz to ./data\FashionMNIST\raw\train-images-idx3-ubyte.gz
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 26.4M/26.4M [00:06<00:00, 4.34MB/s]
Extracting ./data\FashionMNIST\raw\train-images-idx3-ubyte.gz to ./data\FashionMNIST\raw

Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/train-labels-idx1-ubyte.gz to ./data\FashionMNIST\raw\train-labels-idx1-ubyte.gz
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 29.5k/29.5k [00:00<00:00, 181kB/s]
Extracting ./data\FashionMNIST\raw\train-labels-idx1-ubyte.gz to ./data\FashionMNIST\raw

Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-images-idx3-ubyte.gz to ./data\FashionMNIST\raw\t10k-images-idx3-ubyte.gz
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 4.42M/4.42M [00:02<00:00, 1.71MB/s]
Extracting ./data\FashionMNIST\raw\t10k-images-idx3-ubyte.gz to ./data\FashionMNIST\raw

Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz
Downloading http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/t10k-labels-idx1-ubyte.gz to ./data\FashionMNIST\raw\t10k-labels-idx1-ubyte.gz
100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5.15k/5.15k [00:00<?, ?B/s]
Extracting ./data\FashionMNIST\raw\t10k-labels-idx1-ubyte.gz to ./data\FashionMNIST\raw

Dataset: 60,000 train / 10,000 test

Parameters: 636,010

─── Phase 1: SNN Training (floating-point) ──────────────────────
  ep   5/50  loss=0.3959  acc=0.8526 (85.3%)  kappa=0.8362  lr=5.01e-04
  ep  10/50  loss=0.3500  acc=0.8593 (85.9%)  kappa=0.8437  lr=2.51e-04
  ep  15/50  loss=0.3304  acc=0.8647 (86.5%)  kappa=0.8497  lr=1.26e-04
  ep  20/50  loss=0.3211  acc=0.8710 (87.1%)  kappa=0.8567  lr=6.31e-05
  ep  25/50  loss=0.3154  acc=0.8729 (87.3%)  kappa=0.8588  lr=3.16e-05
  ep  30/50  loss=0.3135  acc=0.8721 (87.2%)  kappa=0.8579  lr=1.58e-05
  ep  35/50  loss=0.3121  acc=0.8716 (87.2%)  kappa=0.8573  lr=7.94e-06
  ep  40/50  loss=0.3112  acc=0.8701 (87.0%)  kappa=0.8557  lr=3.98e-06
  ep  45/50  loss=0.3121  acc=0.8688 (86.9%)  kappa=0.8542  lr=2.00e-06
  ep  50/50  loss=0.3120  acc=0.8712 (87.1%)  kappa=0.8569  lr=1.00e-06

  Best floating-point accuracy : 0.8729 (87.29%)

─── Phase 2: Post-Training Quantization ─────────────────────────
  Quantized accuracy : 0.8173 (81.73%)
  Accuracy drop      : 5.56%

─── Phase 3: QAT Fine-tuning (20 epochs) ───────────────────
  (triggered because 0.8173 < target 0.90)
  ft ep   5/20  loss=5.5242  acc=0.1915 (19.1%)  kappa=0.1017
  ft ep  10/20  loss=1.5420  acc=0.3150 (31.5%)  kappa=0.2389
  ft ep  15/20  loss=1.2130  acc=0.3933 (39.3%)  kappa=0.3259
  ft ep  20/20  loss=2.2687  acc=0.1585 (15.8%)  kappa=0.0650

  Final QAT quantized accuracy: 0.1604 (16.04%)