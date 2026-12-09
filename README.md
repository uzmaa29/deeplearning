# deep learning notebooks

my practice repo for learning deep learning. most of these are small experiments, not polished projects. some runs are kept small on purpose (few epochs, small chunks of data) so they finish on a free colab gpu. all numbers below come from the outputs saved in the notebooks.

## layout

notebooks are grouped by topic, in the order they build on each other:

```
notebooks/
├── 01_fundamentals/            neurons, mlps from scratch, keras basics, hyperparameters
├── 02_regularization/          l1/l2, dropout, batch norm, early stopping, data augmentation
├── 03_cnn_transfer_learning/   custom cnn vs vgg16
├── 04_sequence_models/         simplernn vs lstm
├── 05_generative/              autoencoder vs vae, dcgan and distillation
├── 06_detection_segmentation/  yolov11 and u-net
└── wip/                        work in progress
```

## notebooks

| notebook | what it is | dataset | results |
|---|---|---|---|
| `01_fundamentals/neural_network_introduction` | mcculloch-pitts neuron for AND / OR / NOT, and a perceptron for AND | logic gates | basics of how a neuron works |
| `01_fundamentals/custom_nn` | fully connected network in numpy, with forward and backprop and my own optimizers | mnist | ~96.8% test accuracy on a small training subset |
| `01_fundamentals/mnist_digit` | from-scratch network, single vs multi layer, plus hyperparameter runs | mnist | single layer 91.7%, multi layer 96.6% test accuracy |
| `01_fundamentals/dnn_hyperparameters` | deep network with hyperparameter and optimizer comparison | mnist | optimizer runs ~96.1% and ~96.3% test accuracy |
| `02_regularization/regularization` | baseline vs l1, l2, dropout, batch norm, early stopping (keras) | mnist | baseline 98.2%, dropout 98.3%, batch norm 98.1%, l2 97.5%, l1 97.1%, early stopping 97.0% |
| `02_regularization/data_augmentation` | cnn with and without data augmentation | cifar-10 | baseline 69.1% vs augmented 68.6%. augmentation didn't help here, settings probably need tuning |
| `03_cnn_transfer_learning/custom_cnn_vs_vgg16_cifar10` | custom cnn vs vgg16 transfer learning (frozen features) | cifar-10 (subset, 2,000 test images) | cnn 49.6% vs vgg16 64.6% test accuracy, with 5 and 3 epochs |
| `04_sequence_models/rnn_vs_lstm` | simplernn vs lstm, uses the last 12 months to predict the next month | airline passengers | lstm a bit better: rmse 56.2 vs 60.0, mae 47.5 vs 50.9 |
| `05_generative/ae_vs_vae` | autoencoder vs variational autoencoder, 16-dim latent space for the ae | mnist | reconstruction mse: ae 0.0153, vae 0.0417. the vae reconstructs worse but has a smoother latent space |
| `05_generative/dcgan_experiments` | dcgan, a teacher cnn, pruning and knowledge distillation | mnist (subsets) | teacher ~96.3% accuracy, pruned model 96.8%; dcgan trained for 5 epochs |
| `06_detection_segmentation/yolov11_unet_demo` | yolov11 object detection and a u-net for segmentation | coco8 (yolo), oxford-iiit pet (u-net) | yolo map@0.50 0.68 on coco8's tiny val set; u-net iou 0.65 after 5 epochs |
| `wip/mlp_fashion` | mlp on fashion-mnist | fashion-mnist | only data loading and sample images so far, model not built yet |

## setup

easiest: open a notebook in google colab, set the runtime to gpu for the cnn, dcgan and yolo ones, then runtime > run all. datasets download by themselves.

locally:

```
git clone https://github.com/uzmaa29/deeplearning.git
cd deeplearning
pip install -r requirements.txt
jupyter notebook notebooks/
```

the yolo notebook also needs `ultralytics`, which is in `requirements.txt`. versions aren't pinned yet.

## tech stack

python, tensorflow / keras, numpy, pandas, matplotlib, scikit-learn, ultralytics (yolo), tensorflow datasets, tensorflow model optimization (pruning).

## what i learned

- writing a network from scratch in numpy made backprop click in a way keras never did.
- regularization barely changed anything on mnist because the baseline was already strong. should matter more on harder data.
- transfer learning beat my own cnn on cifar-10, even with very few epochs.
- my augmentation experiment made it slightly worse, so it's not a free win.
- the vae reconstructs worse than the plain autoencoder, but its latent space is the useful part.
- tiny test sets (coco8, 29 time-series points) mean the numbers are just a rough signal.

## license

mit. see [LICENSE](LICENSE).
