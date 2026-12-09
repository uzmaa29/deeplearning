# deep learning notebooks

my practice repo for deep learning. i made most of these while learning so they're just experiments, not polished projects. some runs are small on purpose (few epochs, small chunks of data) so they finish on free colab gpu. all numbers below are from the notebook outputs saved in this repo.

## notebooks

| notebook | what it is | dataset | what it shows |
|---|---|---|---|
| `notebooks/01_fundamentals/neural_network_introduction` | mcculloch-pitts neuron for AND / OR / NOT, and a perceptron for AND | logic gates | basics of how a neuron works |
| `notebooks/01_fundamentals/custom_nn` | fully connected network from scratch in numpy, forward + backprop, with my own optimizers | mnist | ~96.8% test accuracy with a small training subset |
| `notebooks/01_fundamentals/mnist_digit` | from-scratch network, single layer vs multi layer, plus hyperparameter runs | mnist | single layer 91.7%, multi layer 96.6% test accuracy |
| `notebooks/01_fundamentals/dnn_hyperparameters` | deep network + hyperparameter / optimizer comparison | mnist | optimizer runs got ~96.1% and ~96.3% test accuracy |
| `notebooks/wip/mlp_fashion` | started an mlp on fashion-mnist | fashion-mnist | only data loading and sample images so far, model not built yet |
| `notebooks/02_regularization/regularization` | baseline vs l1, l2, dropout, batch norm, early stopping (keras) | mnist | baseline 98.2%, dropout 98.3%, batch norm 98.1%, l2 97.5%, l1 97.1%, early stopping 97.0% test accuracy |
| `notebooks/02_regularization/data_augmentation` | cnn with and without data augmentation | cifar-10 | baseline 69.1% vs augmented 68.6%. augmentation didn't help here, settings probably need tuning |
| `notebooks/03_cnn_transfer_learning/custom_cnn_vs_vgg16_cifar10` | custom cnn vs vgg16 transfer learning (frozen features) | cifar-10 (subset, 2000 test images) | cnn 49.6% vs vgg16 64.6% test accuracy, with just 5 and 3 epochs |
| `notebooks/04_sequence_models/rnn_vs_lstm` | simplernn vs lstm, uses last 12 months to predict next month | airline passengers | lstm a bit better: rmse 56.2 vs 60.0, mae 47.5 vs 50.9 |
| `notebooks/05_generative/ae_vs_vae` | autoencoder vs variational autoencoder, 16-dim latent space for the ae | mnist | reconstruction mse: ae 0.0153, vae 0.0417 (vae loses some reconstruction but gets a smoother latent space) |
| `notebooks/05_generative/dcgan_experiments` | mnist experiments: dcgan, a teacher cnn, pruning and knowledge distillation | mnist (subsets) | teacher ~96.3% accuracy, pruned model 96.8%; dcgan trained for 5 epochs |
| `notebooks/06_detection_segmentation/yolov11_unet_demo` | yolov11 object detection + a u-net for segmentation | coco8 (yolo), oxford-iiit pet (u-net) | yolo map@0.50 0.68 on coco8's tiny val set; u-net iou 0.65 after 5 epochs |

## tech stack

python, tensorflow / keras, numpy, pandas, matplotlib, scikit-learn, ultralytics (yolo), tensorflow datasets, tensorflow model optimization (pruning).

## how to run

easiest: open a notebook in google colab, change runtime to gpu for the cnn, dcgan and yolo ones, then runtime > run all. datasets download by themselves.

locally:

```
git clone https://github.com/uzmaa29/deeplearning.git
cd deeplearning
pip install -r requirements.txt
jupyter notebook notebooks/
```

the `wip/` notebook is unfinished.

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

## what i learned

- writing a network from scratch in numpy made backprop finally click, way more than keras ever did.
- regularization barely changed anything on mnist because the baseline was already strong. should matter more on harder data.
- transfer learning beat my own cnn on cifar-10 even with very few epochs.
- my augmentation experiment made it slightly worse, so it's not a free win lol.
- vae reconstructs worse than the plain autoencoder but the latent space is the useful part.
- tiny test sets (coco8, 29 time-series points) mean the numbers are just a rough signal.
